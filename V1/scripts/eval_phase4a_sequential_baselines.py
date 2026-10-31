#!/usr/bin/env python3
"""Non-RL sequential baselines using VOI step-3 logistic models (a)/(b).

(i) never request — E[R] on (a)
(ii) always request metadata — pay c, then E[R] on (b)
(iii) gated: request meta if max_a E[R|a] under (a) < θ, else diagnose with (a);
     if requested, E[R] on (b). Sweep θ → mean R vs avg info cost for c ∈ {0,0.05,0.1,0.25}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.data.metadata_features import MetadataEncoder
from src.evaluation.metrics import evaluate_predictions
from src.rewards import DIAGNOSIS_REWARD_TABLE

T7 = DIAGNOSIS_REWARD_TABLE
COSTS = (0.0, 0.05, 0.1, 0.25)


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(p)


def fit_logit(X, y):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver="lbfgs", max_iter=2000, C=1.0),
    )
    clf.fit(X, y)
    return clf


def net_reward(y, pred, table, requested, info_cost):
    """`requested` is a bool mask; cost = info_cost * mean(requested) even when c=0."""
    m = evaluate_predictions(y, pred, reward_table=table)
    m = dict(m)
    req_rate = float(np.mean(requested))
    m["request_rate"] = req_rate
    m["mean_info_cost"] = float(info_cost * req_rate)
    m["mean_net_reward"] = float(m["mean_reward"] - m["mean_info_cost"])
    return m


def main() -> None:
    ham = load_oof_bundle("ham", source="oof_prior")
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    y_tr, y_va = ham.labels[train_idx], ham.labels[val_idx]
    enc = MetadataEncoder.fit(ham.meta.iloc[train_idx])
    m_tr, m_va = enc.transform(ham.meta.iloc[train_idx]), enc.transform(ham.meta.iloc[val_idx])
    Xa_tr, Xa_va = log_probs(ham.probs[train_idx]), log_probs(ham.probs[val_idx])
    Xb_tr = np.concatenate([Xa_tr, m_tr], axis=1)
    Xb_va = np.concatenate([Xa_va, m_va], axis=1)

    clf_a = fit_logit(Xa_tr, y_tr)
    clf_b = fit_logit(Xb_tr, y_tr)
    pa = clf_a.predict_proba(Xa_va)
    pb = clf_b.predict_proba(Xb_va)
    max_er_a = (pa @ T7.astype(np.float64)).max(axis=1)
    pred_a = expected_reward_predict(pa, T7)
    pred_b = expected_reward_predict(pb, T7)

    out_dir = ROOT / "results" / "raw" / "phase4a_seq_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {"costs": {}, "never_request": {}, "always_metadata": {}}
    # (i) never
    never = evaluate_predictions(y_va, pred_a, reward_table=T7)
    never["mean_info_cost"] = 0.0
    never["mean_net_reward"] = never["mean_reward"]
    never["request_rate"] = 0.0
    results["never_request"] = never

    for c in COSTS:
        # (ii) always
        always = net_reward(y_va, pred_b, T7, np.ones(len(y_va), dtype=bool), c)
        results["always_metadata"][str(c)] = always

        # (iii) gated sweep
        thetas = np.quantile(max_er_a, np.linspace(0.0, 1.0, 41))
        curve = []
        for theta in thetas:
            req = max_er_a < float(theta)
            pred = np.where(req, pred_b, pred_a)
            m = net_reward(y_va, pred, T7, req, c)
            m["theta"] = float(theta)
            curve.append(m)
        results["costs"][str(c)] = {"gated_curve": curve, "always": always}

    # figure: mean net R vs avg info cost for each c
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for c in COSTS:
        curve = results["costs"][str(c)]["gated_curve"]
        ax.plot(
            [p["mean_info_cost"] for p in curve],
            [p["mean_net_reward"] for p in curve],
            "-o",
            markersize=3,
            label=f"gated c={c}",
        )
        al = results["always_metadata"][str(c)]
        ax.scatter([al["mean_info_cost"]], [al["mean_net_reward"]], marker="x", s=60)
    ax.axhline(never["mean_net_reward"], color="k", ls=":", label="never request (a)")
    ax.set_xlabel("average information cost (HAM val)")
    ax.set_ylabel("mean net reward (table R − cost)")
    ax.set_title("Phase 4a: gated metadata request vs cost")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "phase4a_gated_metadata_vs_cost.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    results["figure"] = str(fig_path)
    results["n_val"] = int(len(y_va))
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print("never R", never["mean_reward"])
    for c in COSTS:
        al = results["always_metadata"][str(c)]
        best = max(results["costs"][str(c)]["gated_curve"], key=lambda d: d["mean_net_reward"])
        print(
            f"c={c}: always netR={al['mean_net_reward']:.3f} req=1.0 | "
            f"best gated netR={best['mean_net_reward']:.3f} cost={best['mean_info_cost']:.3f} req={best['request_rate']:.3f}"
        )
    print("Wrote", out_dir / "summary.json", fig_path)


if __name__ == "__main__":
    main()
