#!/usr/bin/env python3
"""Phase 1 val→test collapse diagnostics (feature shift + domain classifier)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle


def entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log2(p), axis=1)


def summarise_block(name: str, feats: np.ndarray, probs: np.ndarray) -> dict:
    norms = np.linalg.norm(feats, axis=1)
    maxp = probs.max(axis=1)
    ent = entropy(probs)
    return {
        "name": name,
        "n": int(len(feats)),
        "feat_l2_norm_mean": float(norms.mean()),
        "feat_l2_norm_std": float(norms.std()),
        "feat_dim_mean_mean": float(feats.mean(axis=0).mean()),
        "feat_dim_mean_std": float(feats.mean(axis=0).std()),
        "feat_dim_std_mean": float(feats.std(axis=0).mean()),
        "feat_dim_std_std": float(feats.std(axis=0).std()),
        "max_prob_mean": float(maxp.mean()),
        "max_prob_std": float(maxp.std()),
        "entropy_bits_mean": float(ent.mean()),
        "entropy_bits_std": float(ent.std()),
    }


def domain_auroc(feats_a: np.ndarray, feats_b: np.ndarray, seed: int = 0) -> dict:
    x = np.concatenate([feats_a, feats_b], axis=0)
    y = np.concatenate([np.zeros(len(feats_a)), np.ones(len(feats_b))]).astype(np.int64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(x, y):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, solver="lbfgs"),
        )
        clf.fit(x[tr], y[tr])
        scores = clf.predict_proba(x[te])[:, 1]
        aucs.append(float(roc_auc_score(y[te], scores)))
    return {
        "n_ham_val": int(len(feats_a)),
        "n_isic_test": int(len(feats_b)),
        "fold_aurocs": aucs,
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs, ddof=1)),
    }


def main() -> None:
    out = ROOT / "results" / "raw" / "phase1_diagnostics"
    out.mkdir(parents=True, exist_ok=True)

    ham = load_ham_skin_rl_bundle()
    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, val_fraction=0.2, seed=111)
    test = load_isic_test_bundle()

    ham_val_f = ham.features[val_idx]
    ham_val_p = ham.probs[val_idx]
    test_f = test.features
    test_p = test.probs

    shift = {
        "ham_val": summarise_block("ham_val", ham_val_f, ham_val_p),
        "isic_test": summarise_block("isic_test", test_f, test_p),
        "deltas": {
            "feat_l2_norm_mean": float(test_f.mean() * 0 + (np.linalg.norm(test_f, axis=1).mean() - np.linalg.norm(ham_val_f, axis=1).mean())),
            "max_prob_mean": float(test_p.max(axis=1).mean() - ham_val_p.max(axis=1).mean()),
            "entropy_bits_mean": float(entropy(test_p).mean() - entropy(ham_val_p).mean()),
        },
    }
    # cleaner deltas
    shift["deltas"] = {
        "feat_l2_norm_mean": shift["isic_test"]["feat_l2_norm_mean"] - shift["ham_val"]["feat_l2_norm_mean"],
        "max_prob_mean": shift["isic_test"]["max_prob_mean"] - shift["ham_val"]["max_prob_mean"],
        "entropy_bits_mean": shift["isic_test"]["entropy_bits_mean"] - shift["ham_val"]["entropy_bits_mean"],
    }
    (out / "feature_shift.json").write_text(json.dumps(shift, indent=2))

    domain = {
        "features_512": domain_auroc(ham_val_f, test_f),
        "probs_7": domain_auroc(ham_val_p, test_p),
    }
    (out / "domain_classifier.json").write_text(json.dumps(domain, indent=2))

    print(json.dumps({"feature_shift": shift, "domain_classifier": domain}, indent=2))


if __name__ == "__main__":
    main()
