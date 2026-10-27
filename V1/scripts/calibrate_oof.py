#!/usr/bin/env python3
"""Calibrate OOF probs: prior correction (RL-train split) + temperature; save features/oof_cal."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cnn.calibration import (
    class_prior,
    ece,
    entropy,
    fit_temperature,
    nll,
    per_class_reliability,
    prior_correct,
    temperature_apply,
)
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.rewards import CLASS_NAMES

SPLIT_SEED = 111
VAL_FRACTION = 0.2


def report(probs, labels) -> dict:
    return {
        "nll": nll(probs, labels),
        "ece15": ece(probs, labels, 15)["ece"],
        "per_class": per_class_reliability(probs, labels),
        "argmax_bacc": float(
            __import__("sklearn.metrics", fromlist=["balanced_accuracy_score"]).balanced_accuracy_score(
                labels, probs.argmax(1)
            )
        ),
    }


def main() -> None:
    ham = load_oof_bundle("ham", source="oof")
    isic = load_oof_bundle("isic_test", source="oof")
    assert ham.lesion_ids is not None
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, VAL_FRACTION, SPLIT_SEED)

    # (a) prior from RL-train split only
    prior = class_prior(ham.labels[train_idx])
    ham_adj = prior_correct(ham.probs, prior)
    isic_adj = prior_correct(isic.probs, prior)

    # (b) temperature on RL-train split only
    T = fit_temperature(ham_adj[train_idx], ham.labels[train_idx])
    ham_cal = temperature_apply(ham_adj, T)
    isic_cal = temperature_apply(isic_adj, T)

    # (c) before/after
    stages = {
        "raw": (ham.probs, isic.probs),
        "prior_corrected": (ham_adj, isic_adj),
        "prior_plus_temperature": (ham_cal, isic_cal),
    }
    cal_report = {
        "split_seed": SPLIT_SEED,
        "prior_rl_train": {CLASS_NAMES[i]: float(prior[i]) for i in range(7)},
        "temperature": T,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "stages": {},
    }
    for name, (h, i) in stages.items():
        cal_report["stages"][name] = {
            "ham_val": report(h[val_idx], ham.labels[val_idx]),
            "isic_test": report(i, isic.labels),
            "ham_train": {"nll": nll(h[train_idx], ham.labels[train_idx]), "ece15": ece(h[train_idx], ham.labels[train_idx])["ece"]},
        }

    # (d) entropy from calibrated probs; keep MI; standardise with train split
    ham_ent = entropy(ham_cal)
    isic_ent = entropy(isic_cal)
    ent_mu, ent_sd = float(ham_ent[train_idx].mean()), float(ham_ent[train_idx].std() + 1e-8)
    mi_mu, mi_sd = float(ham.mutual_info[train_idx].mean()), float(ham.mutual_info[train_idx].std() + 1e-8)
    cal_report["standardisation"] = {
        "entropy_mean": ent_mu,
        "entropy_sd": ent_sd,
        "mi_mean": mi_mu,
        "mi_sd": mi_sd,
        "note": "train-split (lesion-level, seed 111) statistics applied to val and ISIC",
    }

    out_root = ROOT / "features" / "oof_cal"
    for split, bundle, p_cal, ent in (
        ("ham", ham, ham_cal, ham_ent),
        ("isic_test", isic, isic_cal, isic_ent),
    ):
        d = out_root / split
        d.mkdir(parents=True, exist_ok=True)
        payload = {
            "image_ids": bundle.image_ids.astype(str),
            "labels": bundle.labels.astype(np.int64),
            "mean_probs": p_cal.astype(np.float32),
            "pred_entropy": ((ent - ent_mu) / ent_sd).astype(np.float32),
            "mutual_info": ((bundle.mutual_info - mi_mu) / mi_sd).astype(np.float32),
            "pred_entropy_raw": ent.astype(np.float32),
            "mutual_info_raw": bundle.mutual_info.astype(np.float32),
            "class_names": np.array(CLASS_NAMES),
        }
        if bundle.oof_fold is not None:
            payload["oof_fold"] = bundle.oof_fold.astype(np.int64)
        np.savez_compressed(d / "bundle.npz", **payload)
        (d / "meta.json").write_text(
            json.dumps({"n": int(len(bundle.labels)), "keys": list(payload.keys()), "temperature": T}, indent=2)
        )

    res_dir = ROOT / "results" / "raw" / "phase3c_calibration"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "calibration_report.json").write_text(json.dumps(cal_report, indent=2))

    print(f"T = {T:.3f}; prior = {cal_report['prior_rl_train']}")
    for name in stages:
        hv = cal_report["stages"][name]["ham_val"]
        it = cal_report["stages"][name]["isic_test"]
        print(
            f"{name:24s} HAM-val ECE={hv['ece15']:.4f} NLL={hv['nll']:.4f} bacc={hv['argmax_bacc']:.3f} | "
            f"ISIC ECE={it['ece15']:.4f} NLL={it['nll']:.4f} bacc={it['argmax_bacc']:.3f}"
        )
    print("Wrote", out_root, "and", res_dir / "calibration_report.json")


if __name__ == "__main__":
    main()
