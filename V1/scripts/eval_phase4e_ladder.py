#!/usr/bin/env python3
"""Phase 4e ladder eval: table L0→L6, paired tests, bar chart of primary metrics."""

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

from src.evaluation.metrics import paired_bootstrap_test

RUNGS = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]
PRIMARY = ["mean_reward", "malignant_mismanagement"]
SECONDARY = [
    "balanced_accuracy",
    "mel_sensitivity",
    "bcc_sensitivity",
    "benign_false_alarm",
]
N_BOOT = 2000


def load_rung(tag: str):
    p = ROOT / "results" / "raw" / f"phase4e_{tag}" / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def summarize_paired(per_seed):
    return {
        k: {
            "median_p": float(np.median([x["p_value"] for x in per_seed[k]])),
            "mean_diff": float(np.mean([x["diff_estimate"] for x in per_seed[k]])),
            "per_seed": per_seed[k],
        }
        for k in PRIMARY
    }


def main() -> None:
    out = ROOT / "results" / "raw" / "phase4e_ladder"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    for r in RUNGS:
        s = load_rung(r)
        if s is None:
            print("missing", r)
            continue
        data[r] = s

    if not data:
        print("No rung summaries found")
        sys.exit(1)

    from src.agents.dqn import QNetwork
    from src.baselines.expected_cost import expected_reward_predict
    from src.cnn.calibration import class_prior, prior_correct
    from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle
    from src.evaluation.metrics import SCALAR_METRICS, bootstrap_ci, evaluate_predictions
    from src.rewards import DIAGNOSIS_REWARD_TABLE
    import torch

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_ham_skin_rl_bundle()
    test = load_isic_test_bundle()
    train_idx, _ = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    ISIC_RESCALE = 10015.0 / 5000.0
    test_f = (test.features * ISIC_RESCALE).astype(np.float32)
    y = test.labels

    def states_for(prior: bool, state_mode: str = "features_probs"):
        p = test.probs.astype(np.float32)
        if prior:
            pri = class_prior(ham.labels[train_idx])
            p = prior_correct(p, pri).astype(np.float32)
        mode = str(state_mode).lower()
        if mode in ("probs", "probs_only"):
            return p.copy(), p
        return np.concatenate([test_f, p], axis=1), p

    def metric_fn(k):
        if k in SCALAR_METRICS:
            return SCALAR_METRICS[k]
        return lambda yt, yp, _k=k: float(
            evaluate_predictions(yt, yp, reward_table=DIAGNOSIS_REWARD_TABLE)[_k]
        )

    pred_stacks = {}  # rung -> (n_seeds, n)
    er_pred_by_rung = {}
    tables = []
    for r, s in data.items():
        prior = bool(s.get("prior_correct_probs", False))
        state_mode = str(s.get("state_mode", "features_probs"))
        n_feat = int(s.get("n_features", 512))
        n_cls = int(s.get("n_classes", 7))
        st, probs = states_for(prior, state_mode)
        preds = []
        ckpt = ROOT / "results" / "raw" / f"phase4e_{r}"
        for sd in sorted(ckpt.glob("seed_*")):
            if not (sd / "q_network.pt").exists():
                continue
            q = QNetwork(n_feat, n_cls, 7, 0.05).to(device)
            q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
            q.eval()
            with torch.no_grad():
                chunks = []
                for i in range(0, len(st), 256):
                    t = torch.tensor(st[i : i + 256], dtype=torch.float32, device=device)
                    chunks.append(torch.argmax(q(t), dim=1).cpu().numpy())
            preds.append(np.concatenate(chunks))
        pred_stacks[r] = np.stack(preds, axis=0)
        er_pred = expected_reward_predict(probs, DIAGNOSIS_REWARD_TABLE)
        er_pred_by_rung[r] = er_pred
        er = evaluate_predictions(y, er_pred, reward_table=DIAGNOSIS_REWARD_TABLE)

        seed_rows = [
            evaluate_predictions(y, pred_stacks[r][i], reward_table=DIAGNOSIS_REWARD_TABLE)
            for i in range(len(preds))
        ]
        row = {
            "rung": r,
            "n_seeds": len(preds),
            "post_hoc": bool(s.get("post_hoc", False)),
            "state_mode": state_mode,
            "expected_reward": {k: float(er[k]) for k in PRIMARY + SECONDARY if k in er},
        }
        for k in PRIMARY + SECONDARY:
            vals = np.array([sr[k] for sr in seed_rows], dtype=np.float64)
            ci = bootstrap_ci(
                y,
                pred_stacks[r][0],
                metric_fn(k),
                n_boot=N_BOOT,
                seed=0,
            )
            row[k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
                "values": vals.tolist(),
                "seed0_bootstrap_ci": ci,
            }
        tables.append(row)
        print(
            f"{r}: R={row['mean_reward']['mean']:.3f}±{row['mean_reward']['std']:.3f} "
            f"mism={row['malignant_mismanagement']['mean']:.3f} E[R]={er['mean_reward']:.3f}"
        )

    # Paired tests: each rung vs previous; L5 vs L0; L6 vs L0; L6 vs E[R]
    paired = {}
    order = [r for r in RUNGS if r in pred_stacks]
    for i, r in enumerate(order):
        if i == 0:
            continue
        prev = order[i - 1]
        per_seed = {k: [] for k in PRIMARY}
        for s in range(min(pred_stacks[r].shape[0], pred_stacks[prev].shape[0])):
            for k in PRIMARY:
                per_seed[k].append(
                    paired_bootstrap_test(
                        y, pred_stacks[r][s], pred_stacks[prev][s], metric_fn(k), n_boot=N_BOOT, seed=10 + s
                    )
                )
        paired[f"{r}_vs_{prev}"] = summarize_paired(per_seed)

    for tag, a, b, seed0 in [
        ("L5_vs_L0", "L5", "L0", 100),
        ("L6_vs_L0", "L6", "L0", 200),
        ("L6_vs_L5", "L6", "L5", 300),
    ]:
        if a not in pred_stacks or b not in pred_stacks:
            continue
        per_seed = {k: [] for k in PRIMARY}
        for s in range(min(pred_stacks[a].shape[0], pred_stacks[b].shape[0])):
            for k in PRIMARY:
                per_seed[k].append(
                    paired_bootstrap_test(
                        y, pred_stacks[a][s], pred_stacks[b][s], metric_fn(k), n_boot=N_BOOT, seed=seed0 + s
                    )
                )
        paired[tag] = summarize_paired(per_seed)

    if "L6" in pred_stacks:
        er_pred = er_pred_by_rung["L6"]
        per_seed = {k: [] for k in PRIMARY}
        for s in range(pred_stacks["L6"].shape[0]):
            for k in PRIMARY:
                per_seed[k].append(
                    paired_bootstrap_test(
                        y, pred_stacks["L6"][s], er_pred, metric_fn(k), n_boot=N_BOOT, seed=400 + s
                    )
                )
        paired["L6_vs_ER"] = summarize_paired(per_seed)
        print(
            "L6 vs E[R]: ΔR={:.3f} (p={:.3f}) Δmism={:.3f} (p={:.3f})".format(
                paired["L6_vs_ER"]["mean_reward"]["mean_diff"],
                paired["L6_vs_ER"]["mean_reward"]["median_p"],
                paired["L6_vs_ER"]["malignant_mismanagement"]["mean_diff"],
                paired["L6_vs_ER"]["malignant_mismanagement"]["median_p"],
            )
        )

    report = {"rungs": tables, "paired": paired}
    (out / "summary.json").write_text(json.dumps(report, indent=2))

    # Bar chart: mean reward + mismanagement (L6 hatched = post-hoc)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    xs = np.arange(len(tables))
    labels = [t["rung"] for t in tables]
    colors = ["salmon" if t.get("post_hoc") else "steelblue" for t in tables]
    for ax, key, title, ylab in [
        (axes[0], "mean_reward", "ISIC mean table reward", "mean R"),
        (axes[1], "malignant_mismanagement", "ISIC malignant mismanagement", "rate"),
    ]:
        means = [t[key]["mean"] for t in tables]
        stds = [t[key]["std"] for t in tables]
        bars = ax.bar(xs, means, yerr=stds, capsize=3, color=colors, alpha=0.85)
        for bar, t in zip(bars, tables):
            if t.get("post_hoc"):
                bar.set_hatch("//")
                bar.set_edgecolor("0.2")
        if tables and key in tables[0]["expected_reward"]:
            ax.axhline(tables[0]["expected_reward"][key], color="gray", ls="--", label="E[R] (L0–L3 probs)")
        # prior-corrected E[R] from L4/L5/L6
        er_prior = next((t["expected_reward"][key] for t in tables if t["rung"] in ("L4", "L5", "L6") and key in t["expected_reward"]), None)
        if er_prior is not None:
            ax.axhline(er_prior, color="orange", ls=":", label="E[R] (prior-corr probs)")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Phase 4e ladder (ISIC primary; L6 post-hoc)")
    fig.tight_layout()
    fig_path = fig_dir / "phase4e_ladder_primary.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print("Wrote", out / "summary.json", fig_path)


if __name__ == "__main__":
    main()
