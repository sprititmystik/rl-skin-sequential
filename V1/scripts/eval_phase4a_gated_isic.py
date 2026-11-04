#!/usr/bin/env python3
"""Gated metadata baselines: θ chosen on HAM fused-CV, evaluated on ISIC per-fold.

Secondary: HAM in-sample θ curve (labelled). Checks ISIC localisation ⊆ HAM encoder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import load_oof_bundle
from src.data.metadata_features import LOCALISATION_LEVELS, MetadataEncoder, coverage_report
from src.evaluation.metrics import evaluate_predictions
from src.rewards import DIAGNOSIS_REWARD_TABLE

T7 = DIAGNOSIS_REWARD_TABLE
COSTS = (0.0, 0.05, 0.1, 0.25)


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


def fit_logit(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0))
    clf.fit(X, y)
    return clf


def fold_avg_eval(y, pred_folds, table):
    rows = [evaluate_predictions(y, p, reward_table=table) for p in pred_folds]
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows if isinstance(r[k], (int, float))])) for k in keys}


def net_pack(m, request_rate, c):
    m = dict(m)
    m["request_rate"] = float(request_rate)
    m["mean_info_cost"] = float(c * request_rate)
    m["mean_net_reward"] = float(m["mean_reward"] - m["mean_info_cost"])
    return m


def main() -> None:
    # --- localisation check ---
    ham_meta = pd.read_csv(ROOT / "data/raw/HAM10000_metadata.tab", sep="\t")
    isic_meta_raw = pd.read_csv(ROOT / "data/raw/ISIC2018_Task3_Test_GroundTruth.tab", sep="\t")
    isic_meta_raw = isic_meta_raw[isic_meta_raw["image_id"] != "ISIC_0035068"].reset_index(drop=True)
    ham_locs = set(ham_meta["localization"].astype(str).str.strip().str.lower())
    isic_locs = set(isic_meta_raw["localization"].astype(str).str.strip().str.lower())
    enc_levels = set(LOCALISATION_LEVELS)
    loc_report = {
        "isic_not_in_ham": sorted(isic_locs - ham_locs - {"", "nan", "unknown"}),
        "isic_not_in_encoder": sorted(isic_locs - enc_levels - {"", "nan", "unknown"}),
        "coverage": coverage_report(isic_meta_raw),
    }

    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    pa_ham, pb_ham = fused["probs_a"], fused["probs_b"]
    y_ham = fused["labels"]
    pred_a_ham = expected_reward_predict(pa_ham, T7)
    pred_b_ham = expected_reward_predict(pb_ham, T7)
    max_er_ham = (pa_ham @ T7.astype(np.float64)).max(axis=1)

    # Fit global (a)/(b) on ALL HAM for ISIC transfer (encoder + logits)
    ham = load_oof_bundle("ham", source="oof_prior")
    enc = MetadataEncoder.fit(ham.meta)
    Xa = log_probs(ham.probs)
    Xm = enc.transform(ham.meta)
    clf_a = fit_logit(Xa, ham.labels)
    clf_b = fit_logit(np.concatenate([Xa, Xm], axis=1), ham.labels)

    folds = np.load(ROOT / "features/oof_prior/isic_test_folds/folds.npz")
    y_isic = folds["labels"].astype(np.int64)
    isic = load_oof_bundle("isic_test", source="oof_prior")
    assert isic.meta is not None
    # align meta to fold image order
    meta_by_id = isic.meta.set_index("image_id")
    ids = folds["image_ids"].astype(str)
    meta_ord = meta_by_id.loc[ids].reset_index()
    m_isic = enc.transform(meta_ord)

    n_folds = folds["fold_means"].shape[0]
    # per-fold fused-style probs via global classifiers on prior-corrected fold probs
    pa_folds, pb_folds = [], []
    for f in range(n_folds):
        Xa_f = log_probs(folds["fold_means"][f])
        pa_folds.append(clf_a.predict_proba(Xa_f))
        pb_folds.append(clf_b.predict_proba(np.concatenate([Xa_f, m_isic], axis=1)))
    pred_a_folds = [expected_reward_predict(p, T7) for p in pa_folds]
    pred_b_folds = [expected_reward_predict(p, T7) for p in pb_folds]
    max_er_folds = [(p @ T7.astype(np.float64)).max(axis=1) for p in pa_folds]

    out = ROOT / "results" / "raw" / "phase4a_gated_isic"
    out.mkdir(parents=True, exist_ok=True)

    # choose θ on HAM fused: maximize net R for each c (in-sample secondary)
    ham_curves = {}
    chosen_theta = {}
    thetas = np.quantile(max_er_ham, np.linspace(0.0, 1.0, 41))
    for c in COSTS:
        curve = []
        for theta in thetas:
            req = max_er_ham < float(theta)
            pred = np.where(req, pred_b_ham, pred_a_ham)
            m = evaluate_predictions(y_ham, pred, reward_table=T7)
            pack = net_pack(m, float(req.mean()), c)
            pack["theta"] = float(theta)
            curve.append(pack)
        best = max(curve, key=lambda d: d["mean_net_reward"])
        chosen_theta[str(c)] = best["theta"]
        ham_curves[str(c)] = curve

    # ISIC primary with θ from HAM
    isic_results = {}
    for c in COSTS:
        theta = chosen_theta[str(c)]
        # never / always / gated
        never = net_pack(fold_avg_eval(y_isic, pred_a_folds, T7), 0.0, c)
        always = net_pack(fold_avg_eval(y_isic, pred_b_folds, T7), 1.0, c)
        gated_preds = []
        req_rates = []
        for f in range(n_folds):
            req = max_er_folds[f] < theta
            gated_preds.append(np.where(req, pred_b_folds[f], pred_a_folds[f]))
            req_rates.append(float(req.mean()))
        gated = net_pack(fold_avg_eval(y_isic, gated_preds, T7), float(np.mean(req_rates)), c)
        isic_results[str(c)] = {
            "theta_from_ham": theta,
            "never": never,
            "always": always,
            "gated": gated,
        }

    # secondary HAM figure (in-sample θ)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for c in COSTS:
        curve = ham_curves[str(c)]
        ax.plot(
            [p["mean_info_cost"] for p in curve],
            [p["mean_net_reward"] for p in curve],
            "-o",
            markersize=3,
            label=f"gated c={c}",
        )
    ax.set_xlabel("avg info cost (HAM fused-CV, in-sample θ)")
    ax.set_ylabel("mean net reward")
    ax.set_title("Phase 4a secondary: HAM in-sample θ (selection bias)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ham_fig = fig_dir / "phase4a_gated_ham_insample_theta.png"
    fig.savefig(ham_fig, dpi=160)
    plt.close(fig)

    # ISIC primary figure
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for c in COSTS:
        r = isic_results[str(c)]
        ax.scatter([r["never"]["mean_info_cost"]], [r["never"]["mean_net_reward"]], marker="o", color="k")
        ax.scatter([r["always"]["mean_info_cost"]], [r["always"]["mean_net_reward"]], marker="x")
        ax.scatter([r["gated"]["mean_info_cost"]], [r["gated"]["mean_net_reward"]], marker="D", label=f"gated c={c}")
    ax.set_xlabel("avg info cost (ISIC per-fold)")
    ax.set_ylabel("mean net reward")
    ax.set_title("Phase 4a primary: never/always/gated on ISIC (θ from HAM)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    isic_fig = fig_dir / "phase4a_gated_isic_primary.png"
    fig.savefig(isic_fig, dpi=160)
    plt.close(fig)

    summary = {
        "localisation_check": loc_report,
        "chosen_theta_ham": chosen_theta,
        "ham_insample_curves": {k: "see file length" for k in ham_curves},
        "isic_primary": isic_results,
        "figures": {"ham_insample": str(ham_fig), "isic_primary": str(isic_fig)},
    }
    # store full ham curves separately (large)
    (out / "ham_insample_curves.json").write_text(json.dumps(ham_curves, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("loc check", loc_report)
    for c in COSTS:
        r = isic_results[str(c)]
        print(
            f"c={c}: never net={r['never']['mean_net_reward']:.3f} | "
            f"always={r['always']['mean_net_reward']:.3f} | gated={r['gated']['mean_net_reward']:.3f} "
            f"req={r['gated']['request_rate']:.3f} θ={r['theta_from_ham']:.3f}"
        )
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
