#!/usr/bin/env python3
"""Lesion-grouped 5-fold CV VOI: fit (a)/(b)/(c) on 4 folds, predict the 5th; pool.

Saves fused OOF probs under features/oof_prior/ham_fused/ for downstream use.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import load_oof_bundle
from src.data.metadata_features import MetadataEncoder
from src.evaluation.metrics import (
    SCALAR_METRICS,
    bootstrap_metrics,
    evaluate_predictions,
    paired_bootstrap_metrics,
)
from src.rewards import DIAGNOSIS_REWARD_TABLE

T7 = DIAGNOSIS_REWARD_TABLE
N_BOOT = 2000
CV_SEED = 42


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(p)


def fit_logit(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0))
    clf.fit(X, y)
    return clf


def nll(probs, labels, eps=1e-12):
    p = np.clip(probs[np.arange(len(labels)), labels], eps, 1.0)
    return float(-np.mean(np.log(p)))


def main() -> None:
    ham = load_oof_bundle("ham", source="oof_prior")
    assert ham.meta is not None and ham.lesion_ids is not None
    y = ham.labels
    n = len(y)
    groups = ham.lesion_ids
    enc_full = MetadataEncoder.fit(ham.meta)  # global stats for transform consistency note
    # Per-fold we refit encoder on train folds only
    Xa = log_probs(ham.probs)
    ent = ham.pred_entropy[:, None]
    mi = ham.mutual_info[:, None]

    pooled = {k: np.zeros((n, 7), dtype=np.float64) for k in ("a", "b", "c")}
    fold_id = np.full(n, -1, dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    fold_reports = []

    for fold, (tr, te) in enumerate(sgkf.split(np.zeros(n), y, groups)):
        fold_id[te] = fold
        enc = MetadataEncoder.fit(ham.meta.iloc[tr])
        m_tr, m_te = enc.transform(ham.meta.iloc[tr]), enc.transform(ham.meta.iloc[te])
        Xa_tr, Xa_te = Xa[tr], Xa[te]
        Xb_tr = np.concatenate([Xa_tr, m_tr], axis=1)
        Xb_te = np.concatenate([Xa_te, m_te], axis=1)
        Xc_tr = np.concatenate([Xa_tr, ent[tr], mi[tr]], axis=1)
        Xc_te = np.concatenate([Xa_te, ent[te], mi[te]], axis=1)
        for key, Xtr, Xte in (
            ("a", Xa_tr, Xa_te),
            ("b", Xb_tr, Xb_te),
            ("c", Xc_tr, Xc_te),
        ):
            clf = fit_logit(Xtr, y[tr])
            pooled[key][te] = clf.predict_proba(Xte)
        fold_reports.append(
            {
                "fold": fold,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "a_nll": nll(pooled["a"][te], y[te]),
                "b_nll": nll(pooled["b"][te], y[te]),
            }
        )
        print(f"fold {fold}: n_te={len(te)} a_nll={fold_reports[-1]['a_nll']:.3f} b_nll={fold_reports[-1]['b_nll']:.3f}")

    assert (fold_id >= 0).all()

    # E[R] predictions
    pred = {k: expected_reward_predict(pooled[k], T7) for k in pooled}
    point = {k: evaluate_predictions(y, pred[k], reward_table=T7) for k in pred}
    cis = {k: bootstrap_metrics(y, pred[k], n_boot=N_BOOT, seed=0) for k in pred}

    def nll_metric(yt, yp_idx):
        # bootstrap needs (y, pred_labels) — for NLL we need probs; handle separately
        return float("nan")

    # NLL on pooled probs (point + paired bootstrap on per-lesion NLL)
    nll_point = {k: nll(pooled[k], y) for k in pooled}
    rng = np.random.default_rng(0)
    nll_a = -np.log(np.clip(pooled["a"][np.arange(n), y], 1e-12, 1))
    nll_b = -np.log(np.clip(pooled["b"][np.arange(n), y], 1e-12, 1))
    nll_c = -np.log(np.clip(pooled["c"][np.arange(n), y], 1e-12, 1))
    diffs_ba = nll_a - nll_b  # positive => b better (lower NLL)
    diffs_ca = nll_a - nll_c
    boot_ba, boot_ca = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        boot_ba.append(float(diffs_ba[idx].mean()))
        boot_ca.append(float(diffs_ca[idx].mean()))
    boot_ba, boot_ca = np.asarray(boot_ba), np.asarray(boot_ca)

    paired_metrics = paired_bootstrap_metrics(y, pred["b"], pred["a"], n_boot=N_BOOT, seed=0)
    paired_c = paired_bootstrap_metrics(y, pred["c"], pred["a"], n_boot=N_BOOT, seed=1)

    out_feat = ROOT / "features" / "oof_prior" / "ham_fused"
    out_feat.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_feat / "bundle.npz",
        image_ids=ham.image_ids.astype(str),
        labels=y.astype(np.int64),
        lesion_ids=ham.lesion_ids.astype(str),
        probs_a=pooled["a"].astype(np.float32),
        probs_b=pooled["b"].astype(np.float32),
        probs_c=pooled["c"].astype(np.float32),
        cv_fold=fold_id,
        class_names=np.array(["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]),
    )

    report = {
        "cv": "StratifiedGroupKFold_5_seed42_lesion",
        "n": int(n),
        "folds": fold_reports,
        "point_metrics": point,
        "bootstrap_cis": cis,
        "nll": {
            "a": nll_point["a"],
            "b": nll_point["b"],
            "c": nll_point["c"],
            "b_minus_a_nll": nll_point["b"] - nll_point["a"],
            "paired_a_minus_b_nll": {
                "diff_estimate": float(diffs_ba.mean()),
                "ci_low": float(np.quantile(boot_ba, 0.025)),
                "ci_high": float(np.quantile(boot_ba, 0.975)),
                "p_value": float(min(1.0, 2 * min(np.mean(boot_ba <= 0), np.mean(boot_ba >= 0)))),
                "note": "diff = NLL_a − NLL_b; positive means b better",
            },
            "paired_a_minus_c_nll": {
                "diff_estimate": float(diffs_ca.mean()),
                "ci_low": float(np.quantile(boot_ca, 0.025)),
                "ci_high": float(np.quantile(boot_ca, 0.975)),
                "p_value": float(min(1.0, 2 * min(np.mean(boot_ca <= 0), np.mean(boot_ca >= 0)))),
            },
        },
        "paired_b_minus_a_er": paired_metrics,
        "paired_c_minus_a_er": paired_c,
        "delta_mean_reward_b_minus_a": point["b"]["mean_reward"] - point["a"]["mean_reward"],
        "fused_path": str(out_feat / "bundle.npz"),
        "encoder_global_n_features": enc_full.n_features,
    }
    out = ROOT / "results" / "raw" / "phase4a_voi_cv"
    out.mkdir(parents=True, exist_ok=True)
    (out / "voi_cv_report.json").write_text(json.dumps(report, indent=2))
    print(
        f"pooled R a={point['a']['mean_reward']:.3f} b={point['b']['mean_reward']:.3f} "
        f"Δ={report['delta_mean_reward_b_minus_a']:.3f} | NLL a={nll_point['a']:.3f} b={nll_point['b']:.3f}"
    )
    print("Wrote", out / "voi_cv_report.json", out_feat / "bundle.npz")


if __name__ == "__main__":
    main()
