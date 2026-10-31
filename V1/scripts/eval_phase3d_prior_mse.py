#!/usr/bin/env python3
"""Phase 3d: all methods on prior-only OOF probs (features/oof_prior) + MSE DQNs with matched-rate refer baselines.

Reporting: every row has bacc, MEL, BCC, mean R, malignant mismanagement, benign false alarm,
refer rate, 95% lesion-bootstrap CIs; RL rows per-seed mean±SD with per-seed CIs.
Paired tests: vs probs-only DQN (matched seeds / median p) and vs matched-refer-rate entropy baseline.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import QNetwork
from src.baselines.expected_cost import (
    entropy_then_expected_reward,
    expected_reward_predict,
    expected_reward_with_refer,
    tune_class_weights,
    weighted_prob_predict,
)
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.evaluation.metrics import (
    SCALAR_METRICS,
    bootstrap_metrics,
    evaluate_predictions,
    paired_bootstrap_metrics,
    summarize_metrics,
)
from src.rewards import DIAGNOSIS_REWARD_TABLE, REFER_ACTION, reward_table_with_refer

N_BOOT = 2000
BOOT_SEED = 0
REFER_SETTINGS = {"rm1": -1.0, "rm0p5": -0.5, "r0": 0.0}
RL_RUNS = {
    "probs_only": "phase3d_prior_mse_probs_only",
    "rm1": "phase3d_prior_mse_unc_refer_rm1",
    "rm0p5": "phase3d_prior_mse_unc_refer_rm0p5",
    "r0": "phase3d_prior_mse_unc_refer_r0",
}
METRIC_KEYS = [
    "balanced_accuracy",
    "mel_sensitivity",
    "bcc_sensitivity",
    "mean_reward",
    "malignant_mismanagement",
    "benign_false_alarm",
    "refer_rate",
]


def refer_rate_fn(y_true, y_pred):
    return float(np.mean(np.asarray(y_pred) == REFER_ACTION))


def metrics_for_table(table: np.ndarray):
    """SCALAR_METRICS + refer_rate, with mean_reward bound to this reward table."""
    from src.evaluation.metrics import mean_table_reward

    m = dict(SCALAR_METRICS)
    m["mean_reward"] = lambda yt, yp, _t=table: mean_table_reward(yt, yp, table=_t)
    m["refer_rate"] = refer_rate_fn
    return m


@torch.no_grad()
def dqn_stack(ckpt_dir: Path, states: np.ndarray, n_features: int, n_actions: int, device):
    out = []
    for sd in sorted(ckpt_dir.glob("seed_*")):
        if not (sd / "q_network.pt").exists():
            continue
        q = QNetwork(n_features=n_features, n_classes=0, n_actions=n_actions, dropout=0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        chunks = []
        for i in range(0, len(states), 256):
            s = torch.tensor(states[i : i + 256], dtype=torch.float32, device=device)
            chunks.append(torch.argmax(q(s), dim=1).cpu().numpy())
        out.append(np.concatenate(chunks))
    return np.stack(out, axis=0)


def tau_for_target_refer_rate(entropy_val: np.ndarray, target_rate: float) -> float:
    """τ such that P(H > τ) on HAM val ≈ target_rate (quantile)."""
    if target_rate <= 0:
        return float(entropy_val.max() + 1e-6)
    return float(np.quantile(entropy_val, 1.0 - target_rate))


def median_paired(y_true, pred_a, pred_b_stack, metrics, seed=BOOT_SEED):
    """Paired test a−b per matched seed; `pred_a` is fixed or a per-seed list."""
    per = []
    n = pred_b_stack.shape[0]
    if isinstance(pred_a, (list, tuple)):
        n = min(n, len(pred_a))
    for s in range(n):
        a = pred_a[s] if isinstance(pred_a, (list, tuple)) else pred_a
        per.append(
            paired_bootstrap_metrics(y_true, a, pred_b_stack[s], n_boot=N_BOOT, seed=seed + s, metrics=metrics)
        )
    return {
        "per_seed": per,
        "median_p": {m: float(np.median([r[m]["p_value"] for r in per])) for m in metrics},
        "median_diff": {m: float(np.median([r[m]["diff_estimate"] for r in per])) for m in metrics},
    }


def paired_rl_vs_fixed(y_true, rl_stack, fixed_pred, metrics, seed=BOOT_SEED):
    per = [
        paired_bootstrap_metrics(y_true, rl_stack[s], fixed_pred, n_boot=N_BOOT, seed=seed + s, metrics=metrics)
        for s in range(rl_stack.shape[0])
    ]
    return {
        "per_seed": per,
        "median_p": {m: float(np.median([r[m]["p_value"] for r in per])) for m in metrics},
        "median_diff": {m: float(np.median([r[m]["diff_estimate"] for r in per])) for m in metrics},
    }


def fmt_ci(d):
    return f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def fmt_ms(summary, k):
    return f"{summary[k]['mean']:.3f} ± {summary[k]['std']:.3f}"


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham", source="oof_prior")
    test = load_oof_bundle("isic_test", source="oof_prior")
    assert ham.lesion_ids is not None
    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    out = ROOT / "results" / "raw" / "phase3d_prior_mse_eval"
    out.mkdir(parents=True, exist_ok=True)

    # raw (unstandardised) calibrated entropy for threshold rules
    z_ham = np.load(ROOT / "features/oof_prior/ham/bundle.npz")
    z_isic = np.load(ROOT / "features/oof_prior/isic_test/bundle.npz")
    ent_ham = z_ham["pred_entropy_raw"].astype(np.float64)
    ent_isic = z_isic["pred_entropy_raw"].astype(np.float64)

    T7 = DIAGNOSIS_REWARD_TABLE
    met7 = metrics_for_table(T7)

    # ---- deterministic, no refer ----
    tune = tune_class_weights(
        ham.probs[val_idx], ham.labels[val_idx], malignant_grid=(0.5, 1, 2, 4, 8), benign_grid=(0.5, 1, 2)
    )
    (out / "weight_tuning.json").write_text(json.dumps(tune, indent=2))
    det = {
        "cnn_argmax": (test.probs.argmax(1), T7),
        "expected_reward": (expected_reward_predict(test.probs, T7), T7),
        "weighted_probs": (weighted_prob_predict(test.probs, np.array(tune["weights"])), T7),
    }
    # expected+refer for each refer setting
    for tag, rr in REFER_SETTINGS.items():
        Tr = reward_table_with_refer(rr)
        det[f"expected_reward_refer_{tag}"] = (
            expected_reward_with_refer(test.probs, Tr, REFER_ACTION, rr),
            Tr,
        )

    # ---- RL stacks ----
    rl_stacks = {}
    rl_tables = {}
    for tag, rid in RL_RUNS.items():
        d = ROOT / "results" / "raw" / rid
        if not d.exists():
            print("missing", rid)
            continue
        if tag == "probs_only":
            rl_stacks[tag] = dqn_stack(d, test.states_probs, 7, 7, device)
            rl_tables[tag] = T7
        else:
            rl_stacks[tag] = dqn_stack(d, test.states_probs_unc, 9, 8, device)
            rl_tables[tag] = reward_table_with_refer(REFER_SETTINGS[tag])

    # ---- RL val refer rates (for matching) from training summaries ----
    val_refer = {}
    for tag, rid in RL_RUNS.items():
        p = ROOT / "results" / "raw" / rid / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            rr = s["rl_val_summary"].get("refer_rate", {"mean": 0.0})["mean"]
            val_refer[tag] = float(rr)

    # ---- matched-rate entropy baselines (τ from HAM val quantile) ----
    matched = {}
    for tag, rr in REFER_SETTINGS.items():
        if tag not in val_refer:
            continue
        target = val_refer[tag]
        tau = tau_for_target_refer_rate(ent_ham[val_idx], target)
        Tr = reward_table_with_refer(rr)
        pred_val = entropy_then_expected_reward(ham.probs[val_idx], ent_ham[val_idx], tau, T7, REFER_ACTION)
        pred_test = entropy_then_expected_reward(test.probs, ent_isic, tau, T7, REFER_ACTION)
        matched[tag] = {
            "tau": tau,
            "target_val_refer_rate": target,
            "achieved_val_refer_rate": float(np.mean(pred_val == REFER_ACTION)),
            "pred_test": pred_test,
            "table": Tr,
        }
        det[f"entropy_matched_{tag}"] = (pred_test, Tr)

    # ---- full τ sweep curve (ISIC) for the plot, under refer=-1 table ----
    taus = np.quantile(ent_ham[val_idx], np.linspace(0.0, 0.999, 60))
    sweep = []
    for tau in taus:
        pt = entropy_then_expected_reward(test.probs, ent_isic, float(tau), T7, REFER_ACTION)
        m = evaluate_predictions(test.labels, pt, reward_table=reward_table_with_refer(-1.0))
        sweep.append(
            {
                "tau": float(tau),
                "refer_rate": m["refer_rate"],
                "malignant_mismanagement": m["malignant_mismanagement"],
                "mean_reward_rm1": m["mean_reward"],
            }
        )

    # ---- point + CI for deterministic ----
    det_point, det_ci = {}, {}
    for name, (pred, table) in det.items():
        det_point[name] = evaluate_predictions(test.labels, pred, reward_table=table)
        det_ci[name] = bootstrap_metrics(
            test.labels, pred, n_boot=N_BOOT, seed=BOOT_SEED, metrics=metrics_for_table(table)
        )

    # ---- RL per-seed ----
    rl_rows, rl_cis, rl_summary = {}, {}, {}
    for tag, stack in rl_stacks.items():
        table = rl_tables[tag]
        mets = metrics_for_table(table)
        rows = [evaluate_predictions(test.labels, stack[s], reward_table=table) for s in range(stack.shape[0])]
        cis = [bootstrap_metrics(test.labels, stack[s], n_boot=N_BOOT, seed=BOOT_SEED + s, metrics=mets) for s in range(stack.shape[0])]
        rl_rows[tag], rl_cis[tag], rl_summary[tag] = rows, cis, summarize_metrics(rows)

    # ---- paired tests ----
    paired_vs_po = {}
    if "probs_only" in rl_stacks:
        po = rl_stacks["probs_only"]
        for name, (pred, table) in det.items():
            paired_vs_po[name] = median_paired(test.labels, pred, po, metrics_for_table(table))
        for tag in ("rm1", "rm0p5", "r0"):
            if tag in rl_stacks:
                paired_vs_po[f"unc_refer_{tag}"] = median_paired(
                    test.labels, [rl_stacks[tag][s] for s in range(rl_stacks[tag].shape[0])], po, metrics_for_table(rl_tables[tag])
                )
    paired_vs_matched = {}
    for tag in ("rm1", "rm0p5", "r0"):
        if tag in rl_stacks and tag in matched:
            paired_vs_matched[f"unc_refer_{tag}_vs_entropy_matched_{tag}"] = paired_rl_vs_fixed(
                test.labels, rl_stacks[tag], matched[tag]["pred_test"], metrics_for_table(rl_tables[tag])
            )
    # probs-only vs matched rm1 baseline (same table w/ refer col; probs-only never refers)
    if "probs_only" in rl_stacks and "rm1" in matched:
        paired_vs_matched["probs_only_vs_entropy_matched_rm1"] = paired_rl_vs_fixed(
            test.labels, rl_stacks["probs_only"], matched["rm1"]["pred_test"], metrics_for_table(reward_table_with_refer(-1.0))
        )

    # ---- plot: mismanagement vs refer rate ----
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot([s["refer_rate"] for s in sweep], [s["malignant_mismanagement"] for s in sweep], "-", color="gray", label="entropy→E[R] τ sweep (ISIC)")
    colors = {"rm1": "C0", "rm0p5": "C1", "r0": "C2"}
    for tag in ("rm1", "rm0p5", "r0"):
        if tag in rl_rows:
            xs = [r["refer_rate"] for r in rl_rows[tag]]
            ys = [r["malignant_mismanagement"] for r in rl_rows[tag]]
            ax.scatter(xs, ys, color=colors[tag], label=f"unc+refer DQN, refer R={REFER_SETTINGS[tag]} (seeds)", zorder=3)
        if tag in matched:
            m = det_point[f"entropy_matched_{tag}"]
            ax.scatter([m["refer_rate"]], [m["malignant_mismanagement"]], marker="x", color=colors[tag], s=70, zorder=4)
    if "probs_only" in rl_rows:
        ax.scatter([0] * len(rl_rows["probs_only"]), [r["malignant_mismanagement"] for r in rl_rows["probs_only"]], color="k", marker="^", label="probs-only DQN (seeds)", zorder=3)
    ax.scatter([0], [det_point["cnn_argmax"]["malignant_mismanagement"]], color="k", marker="s", label="prior-only CNN argmax")
    ax.scatter([0], [det_point["expected_reward"]["malignant_mismanagement"]], color="C3", marker="D", label="E[R] rule")
    ax.set_xlabel("refer rate (ISIC)")
    ax.set_ylabel("malignant mismanagement (ISIC)")
    ax.set_title("Phase 3d (prior-only + MSE): mismanagement vs refer rate")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "phase3d_mismanagement_vs_refer_rate.png", dpi=160)
    plt.close(fig)

    # ---- confusion matrices: probs-only DQN (seed ensemble majority) vs E[R] ----
    from sklearn.metrics import confusion_matrix
    from src.rewards import CLASS_NAMES
    er_pred = det["expected_reward"][0]
    cm_er = confusion_matrix(test.labels, er_pred, labels=list(range(7))).tolist()
    cm_dqn = None
    if "probs_only" in rl_stacks:
        # per-lesion majority vote across seeds
        from scipy import stats as sp_stats
        maj, _ = sp_stats.mode(rl_stacks["probs_only"], axis=0, keepdims=False)
        maj = np.asarray(maj).ravel().astype(np.int64)
        cm_dqn = confusion_matrix(test.labels, maj, labels=list(range(7))).tolist()
        (out / "confusion_probs_only_dqn_majority.json").write_text(
            json.dumps({"labels": CLASS_NAMES, "matrix": cm_dqn, "note": "majority vote over 5 seeds"}, indent=2)
        )
    (out / "confusion_expected_reward.json").write_text(
        json.dumps({"labels": CLASS_NAMES, "matrix": cm_er}, indent=2)
    )
    # also save per-seed DQN confusion for seed 0 as a concrete example
    if "probs_only" in rl_stacks:
        cm0 = confusion_matrix(test.labels, rl_stacks["probs_only"][0], labels=list(range(7))).tolist()
        (out / "confusion_probs_only_dqn_seed0.json").write_text(
            json.dumps({"labels": CLASS_NAMES, "matrix": cm0, "seed": 0}, indent=2)
        )

    # ---- table ----
    lines = ["method\t" + "\t".join(METRIC_KEYS)]
    for name in det:
        lines.append(name + "\t" + "\t".join(fmt_ci(det_ci[name][k]) for k in METRIC_KEYS))
    for tag in rl_summary:
        lines.append(f"dqn_{tag}\t" + "\t".join(fmt_ms(rl_summary[tag], k) for k in METRIC_KEYS))
    (out / "table_primary.tsv").write_text("\n".join(lines) + "\n")

    summary = {
        "features": "oof_prior", "loss": "mse",
        "weight_tuning": {"n_configurations": tune["n_configurations"], "best_weights": tune["weight_by_class"], "val_mean_reward": tune["val_mean_reward"]},
        "rl_val_refer_rate": val_refer,
        "matched_entropy_baselines": {k: {kk: vv for kk, vv in v.items() if kk not in ("pred_test", "table")} for k, v in matched.items()},
        "tau_sweep_isic": sweep,
        "deterministic": {"point": det_point, "bootstrap_cis": det_ci},
        "rl": {tag: {"summary": rl_summary[tag], "seeds": rl_rows[tag], "seed_bootstrap_cis": rl_cis[tag]} for tag in rl_summary},
        "paired_vs_probs_only_dqn": paired_vs_po,
        "paired_vs_matched_entropy": paired_vs_matched,
        "figure": str(fig_dir / "phase3d_mismanagement_vs_refer_rate.png"),
        "confusion_expected_reward": cm_er,
        "confusion_probs_only_dqn_majority": cm_dqn,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))
    print("matched:", json.dumps(summary["matched_entropy_baselines"], indent=1))
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
