#!/usr/bin/env python3
"""Phase 3a gate checks: OOF/ISIC bacc, domain AUROC, uncertainty→error AUROC."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ham_features import load_isic_test_bundle


def domain_auroc(feats_a: np.ndarray, feats_b: np.ndarray, seed: int = 0) -> dict:
    x = np.concatenate([feats_a, feats_b], axis=0)
    y = np.concatenate([np.zeros(len(feats_a)), np.ones(len(feats_b))]).astype(np.int64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(x, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, solver="lbfgs"))
        clf.fit(x[tr], y[tr])
        aucs.append(float(roc_auc_score(y[te], clf.predict_proba(x[te])[:, 1])))
    return {
        "fold_aurocs": aucs,
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs, ddof=1)),
    }


def uncertainty_error_auroc(uncertainty: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = (y_true != y_pred).astype(np.int64)
    if err.min() == err.max():
        return float("nan")
    return float(roc_auc_score(err, uncertainty))


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    results = ROOT / cfg["results_out"]
    feat = ROOT / cfg["features_out"]

    ham = np.load(feat / "ham" / "bundle.npz", allow_pickle=False)
    isic = np.load(feat / "isic_test" / "bundle.npz", allow_pickle=False)

    ham_pred = ham["mean_probs"].argmax(1)
    isic_pred = isic["mean_probs"].argmax(1)
    ham_bacc = float(balanced_accuracy_score(ham["labels"], ham_pred))
    isic_bacc = float(balanced_accuracy_score(isic["labels"], isic_pred))

    released = load_isic_test_bundle()
    # align released probs to our isic order
    order = {i: k for k, i in enumerate(released.image_ids.astype(str))}
    idx = np.array([order[i] for i in isic["image_ids"].astype(str)])
    released_bacc = float(
        balanced_accuracy_score(released.labels[idx], released.probs[idx].argmax(1))
    )

    dom_probs = domain_auroc(ham["mean_probs"], isic["mean_probs"])
    ham_unc = np.stack([ham["pred_entropy"], ham["mutual_info"]], axis=1)
    isic_unc = np.stack([isic["pred_entropy"], isic["mutual_info"]], axis=1)
    ham_pu = np.concatenate([ham["mean_probs"], ham_unc], axis=1)
    isic_pu = np.concatenate([isic["mean_probs"], isic_unc], axis=1)
    dom_probs_unc = domain_auroc(ham_pu, isic_pu)

    unc_ham = {
        "entropy": uncertainty_error_auroc(ham["pred_entropy"], ham["labels"], ham_pred),
        "mutual_info": uncertainty_error_auroc(ham["mutual_info"], ham["labels"], ham_pred),
    }
    unc_isic = {
        "entropy": uncertainty_error_auroc(isic["pred_entropy"], isic["labels"], isic_pred),
        "mutual_info": uncertainty_error_auroc(isic["mutual_info"], isic["labels"], isic_pred),
    }

    report = {
        "ham_oof_bacc": ham_bacc,
        "isic_ensemble_bacc": isic_bacc,
        "released_isic_bacc": released_bacc,
        "released_paper_ref": 0.778,
        "domain_auroc_probs": dom_probs,
        "domain_auroc_probs_plus_uncertainty": dom_probs_unc,
        "uncertainty_predicts_error_auroc": {"ham_oof": unc_ham, "isic_test": unc_isic},
        "gates": {
            "domain_target": "~0.6 (stop if ≈1)",
            "domain_probs_ok": bool(dom_probs["auroc_mean"] < 0.85),
            "domain_probs_unc_ok": bool(dom_probs_unc["auroc_mean"] < 0.85),
        },
    }
    (results / "gate_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/eval_oof_gates.py configs/phase3a_oof_resnet34.yaml")
        sys.exit(1)
    main(sys.argv[1])
