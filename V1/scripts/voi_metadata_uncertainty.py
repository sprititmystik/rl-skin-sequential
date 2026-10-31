#!/usr/bin/env python3
"""Value-of-information: multinomial logistic on prior-corrected probs ± metadata ± unc.

Fit on HAM RL-train (lesion-level, seed 111); evaluate E[R] rule on HAM val.
Paired bootstrap of (b−a) and (c−a) on mean reward / MEL / mismanagement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.data.metadata_features import MetadataEncoder, coverage_report
from src.evaluation.metrics import evaluate_predictions, paired_bootstrap_metrics
from src.rewards import DIAGNOSIS_REWARD_TABLE

T7 = DIAGNOSIS_REWARD_TABLE
N_BOOT = 2000


def log_probs(p: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(p).astype(np.float64)


def fit_predict(X_tr, y_tr, X_te):
    # multinomial logistic; scale continuous features
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver="lbfgs", max_iter=2000, C=1.0),
    )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)


def main() -> None:
    ham = load_oof_bundle("ham", source="oof_prior")
    assert ham.meta is not None and ham.lesion_ids is not None
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    y_tr, y_va = ham.labels[train_idx], ham.labels[val_idx]
    p_tr, p_va = ham.probs[train_idx], ham.probs[val_idx]
    enc = MetadataEncoder.fit(ham.meta.iloc[train_idx])
    m_tr = enc.transform(ham.meta.iloc[train_idx])
    m_va = enc.transform(ham.meta.iloc[val_idx])
    e_tr = ham.pred_entropy[train_idx][:, None]
    e_va = ham.pred_entropy[val_idx][:, None]
    mi_tr = ham.mutual_info[train_idx][:, None]
    mi_va = ham.mutual_info[val_idx][:, None]

    Xa_tr, Xa_va = log_probs(p_tr), log_probs(p_va)
    Xb_tr = np.concatenate([Xa_tr, m_tr], axis=1)
    Xb_va = np.concatenate([Xa_va, m_va], axis=1)
    Xc_tr = np.concatenate([Xa_tr, e_tr, mi_tr], axis=1)
    Xc_va = np.concatenate([Xa_va, e_va, mi_va], axis=1)

    models = {
        "a_probs": (Xa_tr, Xa_va),
        "b_probs_metadata": (Xb_tr, Xb_va),
        "c_probs_uncertainty": (Xc_tr, Xc_va),
    }
    preds = {}
    metrics = {}
    for name, (Xtr, Xva) in models.items():
        pv = fit_predict(Xtr, y_tr, Xva)
        pred = expected_reward_predict(pv, T7)
        preds[name] = pred
        metrics[name] = evaluate_predictions(y_va, pred, reward_table=T7)
        metrics[name]["n_features"] = int(Xtr.shape[1])

    paired = {
        "b_minus_a": paired_bootstrap_metrics(y_va, preds["b_probs_metadata"], preds["a_probs"], n_boot=N_BOOT, seed=0),
        "c_minus_a": paired_bootstrap_metrics(y_va, preds["c_probs_uncertainty"], preds["a_probs"], n_boot=N_BOOT, seed=1),
    }
    delta_r_b = metrics["b_probs_metadata"]["mean_reward"] - metrics["a_probs"]["mean_reward"]
    delta_r_c = metrics["c_probs_uncertainty"]["mean_reward"] - metrics["a_probs"]["mean_reward"]
    stop = bool(delta_r_b < 0.01)

    # ISIC coverage (for report)
    isic = load_oof_bundle("isic_test", source="oof_prior")
    assert isic.meta is not None
    cov = coverage_report(isic.meta)

    out = {
        "split_seed": 111,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "metadata_encoder": {"age_mean": enc.age_mean, "age_sd": enc.age_sd, "n_features": enc.n_features},
        "isic_metadata_coverage": cov,
        "val_metrics": metrics,
        "delta_mean_reward": {"b_minus_a": delta_r_b, "c_minus_a": delta_r_c},
        "paired_bootstrap": paired,
        "stop_sequential_rethink": stop,
        "stop_threshold": 0.01,
        "note": "If b−a < ~0.01 R, request_metadata adds little at zero cost → sequential design needs rethinking.",
    }
    out_dir = ROOT / "results" / "raw" / "phase4a_voi"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "voi_report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: metrics[k] for k in metrics}, indent=2, default=float))
    print(f"ΔR b−a = {delta_r_b:.4f} | c−a = {delta_r_c:.4f} | stop={stop}")
    print("ISIC coverage", cov)
    print("Wrote", out_dir / "voi_report.json")
    if stop:
        raise SystemExit(2)  # signal rethink; caller decides whether to continue env


if __name__ == "__main__":
    main()
