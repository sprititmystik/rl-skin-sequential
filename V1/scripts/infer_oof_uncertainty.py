#!/usr/bin/env python3
"""OOF / ensemble mean probs + entropy/MI (MC dropout × hflip TTA)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cnn.dataset import LabeledImageDataset, eval_transform
from src.cnn.resnet34_mc import ResNet34MC, enable_mc_dropout
from src.cnn.uncertainty import predictive_entropy_and_mi
from src.features.extract_resnet34 import pick_device
from src.rewards import CLASS_NAMES


def load_fold_model(ckpt: Path, dropout: float, device: torch.device) -> ResNet34MC:
    model = ResNet34MC(dropout=dropout).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    return model


@torch.no_grad()
def mc_tta_probs(
    model: ResNet34MC,
    loader: DataLoader,
    device: torch.device,
    n: int,
    mc_samples: int,
    tta_hflip: bool,
) -> np.ndarray:
    """Return (T, N, C) softmax samples (T = mc_samples). Each sample averages identity ± hflip."""
    enable_mc_dropout(model)
    t_list = []
    for _ in range(mc_samples):
        probs = np.zeros((n, len(CLASS_NAMES)), dtype=np.float64)
        for batch in loader:
            if len(batch) == 3:
                x, _, idx = batch
            else:
                x, idx = batch
            x = x.to(device)
            idx = idx.numpy()
            logits = model(x)
            if tta_hflip:
                logits = 0.5 * (logits + model(torch.flip(x, dims=[-1])))
            p = F.softmax(logits, dim=1).cpu().numpy()
            probs[idx] = p
        t_list.append(probs)
    return np.stack(t_list, axis=0).astype(np.float32)


def save_bundle(
    out_dir: Path,
    image_ids: np.ndarray,
    labels: np.ndarray,
    mean_probs: np.ndarray,
    pred_entropy: np.ndarray,
    mutual_info: np.ndarray,
    fold_id: np.ndarray | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_ids": image_ids.astype(str),
        "labels": labels.astype(np.int64),
        "mean_probs": mean_probs.astype(np.float32),
        "pred_entropy": pred_entropy.astype(np.float32),
        "mutual_info": mutual_info.astype(np.float32),
        "class_names": np.array(CLASS_NAMES),
    }
    if fold_id is not None:
        payload["oof_fold"] = fold_id.astype(np.int64)
    np.savez_compressed(out_dir / "bundle.npz", **payload)
    meta = {
        "n": int(len(image_ids)),
        "class_names": CLASS_NAMES,
        "keys": list(payload.keys()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    results = ROOT / cfg["results_out"]
    folds = json.loads((results / "folds.json").read_text())
    device = pick_device()
    print("device:", device)

    meta = pd.read_csv(ROOT / cfg["metadata_path"], sep="\t")
    meta = meta.sort_values("image_id").reset_index(drop=True)
    label_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    dx = meta["dx"].astype(str).replace({"scc": "akiec"})
    ham_labels = np.array([label_to_idx[x] for x in dx], dtype=np.int64)
    ham_ids = meta["image_id"].astype(str).to_numpy()

    # --- HAM OOF ---
    ham_mc = np.zeros((cfg["mc_samples"], len(ham_ids), 7), dtype=np.float32)
    oof_fold = np.full(len(ham_ids), -1, dtype=np.int64)
    ham_dir = ROOT / cfg["ham_image_dir"]
    tfm = eval_transform(cfg["image_size"])

    for fr in folds["folds"]:
        fold = fr["fold"]
        val_idx = np.array(fr["val_idx"], dtype=np.int64)
        oof_fold[val_idx] = fold
        ds = LabeledImageDataset(ham_dir, ham_ids[val_idx], ham_labels[val_idx], tfm)
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
        model = load_fold_model(results / f"fold_{fold}" / "best.pt", cfg["dropout"], device)
        mc = mc_tta_probs(
            model, loader, device, n=len(val_idx), mc_samples=cfg["mc_samples"], tta_hflip=cfg["tta_hflip"]
        )
        # mc is (T, n_val, C) indexed by dataset order 0..n_val-1 matching val_idx order
        ham_mc[:, val_idx, :] = mc
        print(f"HAM OOF fold {fold}: n={len(val_idx)}")

    assert (oof_fold >= 0).all()
    mean_p, ent, mi = predictive_entropy_and_mi(ham_mc)
    feat_root = ROOT / cfg["features_out"]
    save_bundle(feat_root / "ham", ham_ids, ham_labels, mean_p, ent, mi, fold_id=oof_fold)
    print("Wrote", feat_root / "ham" / "bundle.npz")

    # --- ISIC: average MC mean probs across 5 fold models ---
    gt = pd.read_csv(ROOT / cfg["isic_gt_path"], sep="\t")
    gt = gt[gt["image_id"] != "ISIC_0035068"].reset_index(drop=True)
    isic_ids = gt["image_id"].astype(str).to_numpy()
    isic_labels = np.array([label_to_idx[x] for x in gt["dx"].astype(str)], dtype=np.int64)
    isic_dir = ROOT / cfg["isic_image_dir"]
    ds = LabeledImageDataset(isic_dir, isic_ids, isic_labels, tfm)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    fold_means = []
    fold_ents = []
    fold_mis = []
    for fr in folds["folds"]:
        fold = fr["fold"]
        model = load_fold_model(results / f"fold_{fold}" / "best.pt", cfg["dropout"], device)
        mc = mc_tta_probs(
            model, loader, device, n=len(isic_ids), mc_samples=cfg["mc_samples"], tta_hflip=cfg["tta_hflip"]
        )
        mp, e, m = predictive_entropy_and_mi(mc)
        fold_means.append(mp)
        fold_ents.append(e)
        fold_mis.append(m)
        print(f"ISIC fold {fold} done")

    # Ensemble: average fold mean probs; average uncertainty scalars
    ens_probs = np.mean(fold_means, axis=0).astype(np.float32)
    # Recompute entropy/MI from concatenated MC across folds for a coherent ensemble uncertainty
    # Or average per-fold ent/MI — user asked mean probs from averaging folds; for uncertainty
    # use entropy of ensemble mean + mean of per-fold MI as secondary. Primary: entropy of ens_probs
    # and mean MI across folds.
    ens_ent = (-np.clip(ens_probs, 1e-12, 1) * np.log(np.clip(ens_probs, 1e-12, 1))).sum(axis=1).astype(
        np.float32
    )
    ens_mi = np.mean(fold_mis, axis=0).astype(np.float32)
    save_bundle(feat_root / "isic_test", isic_ids, isic_labels, ens_probs, ens_ent, ens_mi)
    print("Wrote", feat_root / "isic_test" / "bundle.npz")

    report = {
        "ham_n": int(len(ham_ids)),
        "isic_n": int(len(isic_ids)),
        "mc_samples": cfg["mc_samples"],
        "tta_hflip": cfg["tta_hflip"],
        "ham_mean_entropy": float(ent.mean()),
        "isic_mean_entropy": float(ens_ent.mean()),
    }
    (results / "infer_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/infer_oof_uncertainty.py configs/phase3a_oof_resnet34.yaml")
        sys.exit(1)
    main(sys.argv[1])
