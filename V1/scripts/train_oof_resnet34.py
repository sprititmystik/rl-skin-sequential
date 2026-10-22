#!/usr/bin/env python3
"""Phase 3a: 5-fold StratifiedGroupKFold fine-tune of ImageNet ResNet-34 on HAM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cnn.dataset import LabeledImageDataset, eval_transform, train_transform
from src.cnn.resnet34_mc import ResNet34MC
from src.features.extract_resnet34 import pick_device
from src.rewards import CLASS_NAMES


def class_weights(labels: np.ndarray, n_classes: int = 7) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def eval_bacc(model, loader, device) -> float:
    model.eval()
    ys, preds = [], []
    for batch in loader:
        x, y, _ = batch
        x = x.to(device)
        logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        ys.append(y.numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    return float(balanced_accuracy_score(y_true, y_pred))


def train_fold(
    fold: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    image_ids: np.ndarray,
    labels: np.ndarray,
    cfg: dict,
    device: torch.device,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = ROOT / cfg["ham_image_dir"]
    train_ds = LabeledImageDataset(
        img_dir, image_ids[train_idx], labels[train_idx], train_transform(cfg["image_size"])
    )
    val_ds = LabeledImageDataset(
        img_dir, image_ids[val_idx], labels[val_idx], eval_transform(cfg["image_size"])
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"]
    )

    model = ResNet34MC(dropout=cfg["dropout"]).to(device)
    cw = class_weights(labels[train_idx]).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    history = []
    best_bacc = -1.0
    best_epoch = -1
    patience_left = cfg["patience"]
    ckpt_path = out_dir / "best.pt"

    for epoch in range(cfg["max_epochs"]):
        model.train()
        losses = []
        for x, y, _ in tqdm(train_loader, desc=f"fold{fold} ep{epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses))
        val_bacc = eval_bacc(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss, "val_bacc": val_bacc}
        history.append(row)
        print(f"fold {fold} epoch {epoch}: loss={train_loss:.4f} val_bacc={val_bacc:.4f}")
        if val_bacc > best_bacc + 1e-4:
            best_bacc = val_bacc
            best_epoch = epoch
            patience_left = cfg["patience"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "fold": fold,
                    "epoch": epoch,
                    "val_bacc": val_bacc,
                    "class_names": CLASS_NAMES,
                },
                ckpt_path,
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"fold {fold}: early stop at epoch {epoch}")
                break

    meta = {
        "fold": fold,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "best_epoch": best_epoch,
        "best_val_bacc": best_bacc,
        "history": history,
        "train_class_counts": np.bincount(labels[train_idx], minlength=7).tolist(),
        "val_class_counts": np.bincount(labels[val_idx], minlength=7).tolist(),
    }
    (out_dir / "history.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = ROOT / cfg["results_out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(Path(config_path).read_text())

    meta = pd.read_csv(ROOT / cfg["metadata_path"], sep="\t")
    meta = meta.sort_values("image_id").reset_index(drop=True)
    label_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    # map scc→akiec if present
    dx = meta["dx"].astype(str).replace({"scc": "akiec"})
    labels = np.array([label_to_idx[x] for x in dx], dtype=np.int64)
    image_ids = meta["image_id"].astype(str).to_numpy()
    lesion_ids = meta["lesion_id"].astype(str).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    fold_rows = []
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(image_ids, labels, groups=lesion_ids)):
        fold_rows.append(
            {
                "fold": fold,
                "train_idx": train_idx.astype(int).tolist(),
                "val_idx": val_idx.astype(int).tolist(),
                "val_image_ids": image_ids[val_idx].tolist(),
            }
        )
    (out / "folds.json").write_text(json.dumps({"seed": cfg["seed"], "n_folds": cfg["n_folds"], "folds": fold_rows}, indent=2))
    print(f"Saved folds → {out / 'folds.json'}")

    device = pick_device()
    print("device:", device)
    resume = bool(cfg.get("resume", True))
    summaries = []
    for fr in fold_rows:
        fold = fr["fold"]
        fold_dir = out / f"fold_{fold}"
        hist_path = fold_dir / "history.json"
        ckpt_path = fold_dir / "best.pt"
        if resume and hist_path.exists() and ckpt_path.exists():
            meta = json.loads(hist_path.read_text())
            print(f"fold {fold}: skip (resume) best_val_bacc={meta.get('best_val_bacc')}")
            summaries.append(meta)
            continue
        # Incomplete fold (e.g. killed mid-run): retrain from scratch
        if fold_dir.exists() and not hist_path.exists():
            print(f"fold {fold}: incomplete checkpoint — retraining")
        train_idx = np.array(fr["train_idx"], dtype=np.int64)
        val_idx = np.array(fr["val_idx"], dtype=np.int64)
        summaries.append(
            train_fold(fold, train_idx, val_idx, image_ids, labels, cfg, device, fold_dir)
        )

    summary = {
        "run_id": cfg["run_id"],
        "device": str(device),
        "folds": summaries,
        "mean_best_val_bacc": float(np.mean([s["best_val_bacc"] for s in summaries])),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_oof_resnet34.py configs/phase3a_oof_resnet34.yaml")
        sys.exit(1)
    main(sys.argv[1])
