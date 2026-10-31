#!/usr/bin/env python3
"""Close Phase 3: add E[R]+refer θ-sweep to the 3e figure; matched-rate DQN vs E[R]+refer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.expected_cost import (
    entropy_then_expected_reward,
    expected_reward_predict,
    expected_reward_with_refer,
)
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.evaluation.metrics import evaluate_predictions
from src.rewards import DIAGNOSIS_REWARD_TABLE, REFER_ACTION, reward_table_with_refer

T7 = DIAGNOSIS_REWARD_TABLE
REFER_SETTINGS = {"rm1": -1.0, "rm0p5": -0.5, "r0": 0.0}
RL_RUNS = {
    "rm1": "phase3e_prior_mse_unc_refer_rm1",
    "rm0p5": "phase3e_prior_mse_unc_refer_rm0p5",
    "r0": "phase3e_prior_mse_unc_refer_r0",
}


def fold_avg_metric(y, pred_folds, table, key):
    return float(np.mean([evaluate_predictions(y, p, reward_table=table)[key] for p in pred_folds]))


def theta_for_target_refer_rate(max_er_val: np.ndarray, target_rate: float) -> float:
    """θ such that P(max_a E[R|a] < θ) ≈ target on HAM val."""
    if target_rate <= 0:
        return float(max_er_val.min() - 1e-6)
    # θ = quantile of max E[R] at target_rate
    return float(np.quantile(max_er_val, target_rate))


def main() -> None:
    ham = load_oof_bundle("ham", source="oof_prior")
    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    folds = np.load(ROOT / "features/oof_prior/isic_test_folds/folds.npz")
    y = folds["labels"].astype(np.int64)
    probs_f = folds["fold_means"].astype(np.float64)
    ent_raw = folds["fold_ents_raw"].astype(np.float64)
    n_folds = probs_f.shape[0]

    z_ham = np.load(ROOT / "features/oof_prior/ham/bundle.npz")
    ent_ham = z_ham["pred_entropy_raw"].astype(np.float64)

    # val max E[R]
    exp_val = ham.probs[val_idx] @ T7.astype(np.float64)
    max_er_val = exp_val.max(axis=1)

    # load previous 3e summary for DQN seed points / val refer
    prev = json.loads((ROOT / "results/raw/phase3e_prior_mse_eval/summary.json").read_text())
    val_refer = prev["rl_val_refer_rate"]
    rl_primary = prev["rl_primary"]

    # entropy sweep (reuse)
    taus = np.quantile(ent_ham[val_idx], np.linspace(0.0, 0.999, 60))
    ent_sweep = []
    for tau in taus:
        preds = [
            entropy_then_expected_reward(probs_f[f], ent_raw[f], float(tau), T7, REFER_ACTION)
            for f in range(n_folds)
        ]
        ent_sweep.append(
            {
                "tau": float(tau),
                "refer_rate": fold_avg_metric(y, preds, reward_table_with_refer(-1.0), "refer_rate"),
                "malignant_mismanagement": fold_avg_metric(
                    y, preds, reward_table_with_refer(-1.0), "malignant_mismanagement"
                ),
            }
        )

    # E[R]+refer θ sweep: θ over range of max E[R] on val
    thetas = np.quantile(max_er_val, np.linspace(0.0, 0.999, 60))
    er_sweep = []
    for theta in thetas:
        Tr = reward_table_with_refer(-1.0)  # reward table for metrics; threshold is theta
        preds = [expected_reward_with_refer(probs_f[f], Tr, REFER_ACTION, float(theta)) for f in range(n_folds)]
        er_sweep.append(
            {
                "theta": float(theta),
                "refer_rate": fold_avg_metric(y, preds, Tr, "refer_rate"),
                "malignant_mismanagement": fold_avg_metric(y, preds, Tr, "malignant_mismanagement"),
                "mean_reward": fold_avg_metric(y, preds, Tr, "mean_reward"),
            }
        )

    # matched θ for each DQN refer setting
    matched = {}
    for tag, rr in REFER_SETTINGS.items():
        target = float(val_refer.get(tag, 0.0))
        theta = theta_for_target_refer_rate(max_er_val, target)
        Tr = reward_table_with_refer(rr)
        # use theta as threshold (not rr) for matching rate; metrics under Tr with that threshold
        preds = [expected_reward_with_refer(probs_f[f], Tr, REFER_ACTION, theta) for f in range(n_folds)]
        pred_val = expected_reward_with_refer(ham.probs[val_idx], Tr, REFER_ACTION, theta)
        point = {
            k: fold_avg_metric(y, preds, Tr, k)
            for k in (
                "balanced_accuracy",
                "mel_sensitivity",
                "bcc_sensitivity",
                "mean_reward",
                "malignant_mismanagement",
                "benign_false_alarm",
                "refer_rate",
            )
        }
        matched[tag] = {
            "theta": theta,
            "target_val_refer_rate": target,
            "achieved_val_refer_rate": float(np.mean(pred_val == REFER_ACTION)),
            "isic_per_fold": point,
        }

    # figure
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(
        [s["refer_rate"] for s in ent_sweep],
        [s["malignant_mismanagement"] for s in ent_sweep],
        "-",
        color="gray",
        label="entropy→E[R] τ sweep",
    )
    ax.plot(
        [s["refer_rate"] for s in er_sweep],
        [s["malignant_mismanagement"] for s in er_sweep],
        "--",
        color="C4",
        label="E[R]+refer θ sweep",
    )
    colors = {"rm1": "C0", "rm0p5": "C1", "r0": "C2"}
    for tag in ("rm1", "rm0p5", "r0"):
        if tag in rl_primary:
            xs = [r["refer_rate"] for r in rl_primary[tag]["seeds"]]
            ys = [r["malignant_mismanagement"] for r in rl_primary[tag]["seeds"]]
            ax.scatter(xs, ys, color=colors[tag], label=f"unc+refer DQN R={REFER_SETTINGS[tag]}", zorder=3)
        m = matched[tag]["isic_per_fold"]
        ax.scatter([m["refer_rate"]], [m["malignant_mismanagement"]], marker="x", color=colors[tag], s=80, zorder=4)
        # also mark entropy-matched from prev if present
        if f"entropy_matched_{tag}" in prev.get("deterministic_primary", {}).get("point", {}):
            ep = prev["deterministic_primary"]["point"][f"entropy_matched_{tag}"]
            ax.scatter([ep["refer_rate"]], [ep["malignant_mismanagement"]], marker="+", color=colors[tag], s=80, zorder=4)
    if "probs_only" in rl_primary:
        ax.scatter(
            [0] * len(rl_primary["probs_only"]["seeds"]),
            [r["malignant_mismanagement"] for r in rl_primary["probs_only"]["seeds"]],
            color="k",
            marker="^",
            label="probs-only DQN",
            zorder=3,
        )
    ax.set_xlabel("refer rate (ISIC, per-fold avg)")
    ax.set_ylabel("malignant mismanagement (ISIC, per-fold avg)")
    ax.set_title("Phase 3e close: entropy τ vs E[R]+refer θ (× = θ-matched, + = τ-matched)")
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_fig = fig_dir / "phase3e_mismanagement_vs_refer_rate.png"
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)

    out = ROOT / "results" / "raw" / "phase3e_prior_mse_eval"
    report = {
        "entropy_sweep": ent_sweep,
        "er_refer_theta_sweep": er_sweep,
        "matched_er_refer_theta": matched,
        "figure": str(out_fig),
        "ensembling_bonus_note": "5-fold ensembling gives +0.135 R (0.491→0.626 primary→secondary E[R]), larger than any RL effect.",
    }
    (out / "phase3_close_sweeps.json").write_text(json.dumps(report, indent=2))
    print("matched θ:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "isic_per_fold"} | {"isic_R": v["isic_per_fold"]["mean_reward"], "isic_mism": v["isic_per_fold"]["malignant_mismanagement"], "isic_refer": v["isic_per_fold"]["refer_rate"]} for k, v in matched.items()}, indent=2))
    print("Wrote", out_fig)


if __name__ == "__main__":
    main()
