#!/usr/bin/env python3
"""ISIC-only re-inference: save per-fold MC/TTA probs + entropy + MI (HAM untouched).

Writes features/oof/isic_test_folds/fold_{k}/bundle.npz and a stacked folds.npz.
Does not overwrite features/oof/isic_test/ (ensemble) unless --also-refresh-ensemble.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cnn.dataset import LabeledImageDataset, eval_transform
from src.cnn.resnet34_mc import ResNet34MC, enable_mc_dropout
from src.cnn.uncertainty import predictive_entropy_and_mi
from src.features.extract_resnet34 import pick_device
from src.rewards import CLASS_NAMES
import torch.nn.functional as F


def load_fold_model(ckpt: Path, dropout: float, device: torch.device) -> ResNet34MC:
    model = ResNet34MC(dropout=dropout).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    return model


@torch.no_grad()
def mc_tta_probs(model, loader, device, n, mc_samples, tta_hflip):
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
            probs[idx] = F.softmax(logits, dim=1).cpu().numpy()
        t_list.append(probs)
    return np.stack(t_list, axis=0).astype(np.float32)


def save_bundle(out_dir, image_ids, labels, mean_probs, pred_entropy, mutual_info):
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_ids": image_ids.astype(str),
        "labels": labels.astype(np.int64),
        "mean_probs": mean_probs.astype(np.float32),
        "pred_entropy": pred_entropy.astype(np.float32),
        "mutual_info": mutual_info.astype(np.float32),
        "class_names": np.array(CLASS_NAMES),
    }
    np.savez_compressed(out_dir / "bundle.npz", **payload)
    (out_dir / "meta.json").write_text(json.dumps({"n": int(len(image_ids)), "keys": list(payload.keys())}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/phase3a_oof_resnet34.yaml")
    ap.add_argument("--also-refresh-ensemble", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    results = ROOT / cfg["results_out"]
    folds = json.loads((results / "folds.json").read_text())
    device = pick_device()
    print("device:", device)

    label_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    gt = pd.read_csv(ROOT / cfg["isic_gt_path"], sep="\t")
    gt = gt[gt["image_id"] != "ISIC_0035068"].reset_index(drop=True)
    isic_ids = gt["image_id"].astype(str).to_numpy()
    isic_labels = np.array([label_to_idx[x] for x in gt["dx"].astype(str)], dtype=np.int64)
    isic_dir = ROOT / cfg["isic_image_dir"]
    tfm = eval_transform(cfg["image_size"])
    ds = LabeledImageDataset(isic_dir, isic_ids, isic_labels, tfm)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    out_root = ROOT / cfg["features_out"] / "isic_test_folds"
    out_root.mkdir(parents=True, exist_ok=True)

    fold_means, fold_ents, fold_mis = [], [], []
    for fr in folds["folds"]:
        fold = int(fr["fold"])
        fold_dir = out_root / f"fold_{fold}"
        if (fold_dir / "bundle.npz").exists():
            z = np.load(fold_dir / "bundle.npz")
            fold_means.append(z["mean_probs"].astype(np.float32))
            fold_ents.append(z["pred_entropy"].astype(np.float32))
            fold_mis.append(z["mutual_info"].astype(np.float32))
            print(f"ISIC fold {fold}: resume from {fold_dir / 'bundle.npz'}")
            continue
        model = load_fold_model(results / f"fold_{fold}" / "best.pt", cfg["dropout"], device)
        mc = mc_tta_probs(
            model, loader, device, n=len(isic_ids), mc_samples=cfg["mc_samples"], tta_hflip=cfg["tta_hflip"]
        )
        mp, e, m = predictive_entropy_and_mi(mc)
        fold_means.append(mp)
        fold_ents.append(e)
        fold_mis.append(m)
        save_bundle(fold_dir, isic_ids, isic_labels, mp, e, m)
        print(f"ISIC fold {fold}: wrote {fold_dir / 'bundle.npz'}")

    fold_means_a = np.stack(fold_means, axis=0).astype(np.float32)
    fold_ents_a = np.stack(fold_ents, axis=0).astype(np.float32)
    fold_mis_a = np.stack(fold_mis, axis=0).astype(np.float32)
    np.savez_compressed(
        out_root / "folds.npz",
        image_ids=isic_ids.astype(str),
        labels=isic_labels.astype(np.int64),
        fold_means=fold_means_a,
        fold_ents=fold_ents_a,
        fold_mis=fold_mis_a,
        class_names=np.array(CLASS_NAMES),
    )
    (out_root / "meta.json").write_text(
        json.dumps(
            {
                "n": int(len(isic_ids)),
                "n_folds": int(fold_means_a.shape[0]),
                "mc_samples": cfg["mc_samples"],
                "tta_hflip": cfg["tta_hflip"],
                "note": "Per-fold ISIC states; HAM OOF untouched. Ensemble remains features/oof/isic_test/.",
            },
            indent=2,
        )
    )
    print("Wrote", out_root / "folds.npz")

    if args.also_refresh_ensemble:
        ens_probs = fold_means_a.mean(axis=0)
        ens_ent = (-np.clip(ens_probs, 1e-12, 1) * np.log(np.clip(ens_probs, 1e-12, 1))).sum(axis=1).astype(
            np.float32
        )
        ens_mi = fold_mis_a.mean(axis=0)
        save_bundle(ROOT / cfg["features_out"] / "isic_test", isic_ids, isic_labels, ens_probs, ens_ent, ens_mi)
        print("Refreshed ensemble", ROOT / cfg["features_out"] / "isic_test" / "bundle.npz")


if __name__ == "__main__":
    main()
