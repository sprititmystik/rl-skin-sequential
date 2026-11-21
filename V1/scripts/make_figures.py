#!/usr/bin/env python3
"""Regenerate paper figures F1–F6 from results/final/numbers.json (+ raw summaries).

IEEE single-column width ≈ 3.5 in. Outputs PDF + PNG under results/figures/.
Does not require raw images — only JSON summaries.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
FINAL = ROOT / "results" / "final"
FIG = ROOT / "results" / "figures"
COL_W = 3.5
DPI = 300

# Consistent palette (colourblind-friendly)
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_GRAY = "#666666"
C_SKY = "#56B4E9"


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"{name}.{ext}"
        fig.savefig(p)
        print("Wrote", p)
    plt.close(fig)


def load_numbers():
    p = FINAL / "numbers.json"
    if not p.exists():
        raise SystemExit("Run scripts/build_final_numbers.py first")
    return json.loads(p.read_text())


def f1_ladder(num):
    rows = [r for r in num["T2_ladder"]["rows"] if r["rung"].startswith("L") and "ens" not in r["rung"]]
    labels = [r["rung"] for r in rows]
    xs = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2.05, COL_W * 0.85))
    for ax, key, title, ylab, color in [
        (axes[0], "mean_reward", "ISIC mean reward", "mean R", C_BLUE),
        (axes[1], "malignant_mismanagement", "ISIC malignant mismanagement", "rate", C_RED),
    ]:
        means = [r[key]["mean"] for r in rows]
        stds = [r[key].get("std") or 0 for r in rows]
        colors = [C_ORANGE if r.get("post_hoc") else color for r in rows]
        ax.bar(xs, means, yerr=stds, color=colors, alpha=0.9, capsize=2, width=0.75)
        er0 = rows[0].get("expected_reward_mean_reward")
        er5 = next(r for r in rows if r["rung"] == "L5").get("expected_reward_mean_reward")
        if key == "mean_reward" and er0 is not None:
            ax.axhline(er0, color=C_GRAY, ls="--", lw=1, label="E[R] (raw probs)")
        if key == "mean_reward" and er5 is not None:
            ax.axhline(er5, color=C_ORANGE, ls=":", lw=1, label="E[R] (prior-corr)")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        if key == "mean_reward":
            ax.legend(loc="lower left", frameon=False)
    fig.suptitle("F1  Phase 4e ladder (L6 post-hoc)", y=1.02)
    fig.tight_layout()
    save(fig, "F1_ladder")


def f2_tradeoff(num):
    """Reward vs mismanagement for one-step methods."""
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95))
    points = []
    for r in num["T2_ladder"]["rows"]:
        if not r["rung"].startswith("L"):
            continue
        points.append(
            (
                r["malignant_mismanagement"]["mean"],
                r["mean_reward"]["mean"],
                r["malignant_mismanagement"].get("std") or 0,
                r["mean_reward"].get("std") or 0,
                r["rung"],
                C_ORANGE if r.get("post_hoc") or "ens" in r["rung"] else C_BLUE,
            )
        )
    # Phase 6 A/C/A+C
    for idea, color in [
        ("A", C_PURPLE),
        ("C", C_GREEN),
        ("A+C", C_SKY),
    ]:
        row = next(x for x in num["T4_exploration"] if x["idea"] == idea)
        d = row["detail"]
        R = d["R"]["mean"] if isinstance(d["R"], dict) else d["R"]
        mism = d["mism"]["mean"] if isinstance(d["mism"], dict) else d["mism"]
        Rs = d["R"].get("std", 0) if isinstance(d["R"], dict) else 0
        ms = d["mism"].get("std", 0) if isinstance(d["mism"], dict) else 0
        points.append((mism, R, ms, Rs, idea, color))

    # E[R] prior-corr
    er = num["aux"]["ER_prior_corr_isic_R"]
    # E[R] mism from L5 expected_reward block
    ladder = json.loads((RAW / "phase4e_ladder" / "summary.json").read_text())
    l5 = next(r for r in ladder["rungs"] if r["rung"] == "L5")
    er_mism = l5["expected_reward"]["malignant_mismanagement"]
    points.append((er_mism, er, 0, 0, "E[R]", C_GRAY))

    # CNN from phase1
    p1 = json.loads((RAW / "phase1_onestep_dqn" / "summary.json").read_text())
    # CNN mism not always in cnn_test — skip if missing
    cnn = p1["cnn_test"]
    if "malignant_mismanagement" in cnn:
        points.append((cnn["malignant_mismanagement"], cnn["mean_reward"], 0, 0, "CNN", "#000000"))

    for mism, R, mstd, Rstd, lab, col in points:
        ax.errorbar(mism, R, xerr=mstd, yerr=Rstd, fmt="o", color=col, markersize=5, capsize=2, alpha=0.9)
        ax.annotate(lab, (mism, R), textcoords="offset points", xytext=(4, 3), fontsize=6)

    # Pareto frontier among labelled methods (lower mism, higher R)
    pts = sorted([(m, R, lab) for m, R, _, _, lab, _ in points], key=lambda t: t[0])
    frontier = []
    best_r = -1e9
    for m, R, lab in pts:
        if R > best_r:
            frontier.append((m, R))
            best_r = R
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, color=C_GRAY, ls="--", lw=0.8, alpha=0.7, label="frontier")

    ax.set_xlabel("malignant mismanagement")
    ax.set_ylabel("ISIC mean reward")
    ax.set_title("F2  One-step reward–safety trade-off")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "F2_tradeoff")


def f3_netR_vs_cost(num):
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.9))
    costs = [0.05, 0.1, 0.25]

    def val(x):
        return x["mean"] if isinstance(x, dict) else x

    def std(x):
        return x.get("std", 0) if isinstance(x, dict) else 0

    never, always, gated, raw, fused, f4c, f4c_se = [], [], [], [], [], [], []
    for c in ["0.05", "0.1", "0.25"]:
        b = num["T3_sequential"][c]
        never.append(val(b["never"]["isic_net_R"]))
        always.append(val(b["always"]["isic_net_R"]))
        gated.append(val(b["gated"]["isic_net_R"]))
        raw.append(val(b["raw_ddqn_4b"]["isic_net_R"]))
        fused.append(val(b["fused_ddqn_4d"]["isic_net_R"]))
        f4c.append(val(b["phase4f_C"]["isic_net_R"]))
        f4c_se.append(std(b["phase4f_C"]["isic_net_R"]))

    ax.plot(costs, never, "x-", color="k", label="never", ms=6)
    ax.plot(costs, always, "^-", color=C_GRAY, label="always", ms=5)
    ax.plot(costs, gated, "s-", color=C_BLUE, label="gated", ms=5)
    ax.errorbar(costs, raw, fmt="o--", color=C_ORANGE, label="raw DDQN", ms=4, alpha=0.85)
    ax.errorbar(costs, fused, fmt="D--", color=C_PURPLE, label="fused DDQN", ms=4, alpha=0.85)
    ax.errorbar(costs, f4c, yerr=f4c_se, fmt="o-", color=C_GREEN, label="4f-C", ms=5, capsize=2)
    ens = num["T3_sequential"]["0.05"]["phase4f_C_ensemble"]["isic_net_R"]
    ax.scatter([0.05], [val(ens)], marker="*", s=60, color=C_RED, zorder=5, label="4f-C ens.")
    ax.set_xlabel("information cost c")
    ax.set_ylabel("ISIC mean net reward")
    ax.set_title("F3  Net reward vs information cost")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "F3_netR_vs_cost")


def f4_when_ask(num):
    """Request behaviour: (a) E[R] decision change; (b) max-p bins; (c) true class — HAM + ISIC."""
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2.1, COL_W * 0.8))
    ind = num["aux"]["phase4b_c0_indifference"]
    ax = axes[0]
    ax.bar(
        [0, 1],
        [ind["mean_request_rate_when_changes"], ind["mean_request_rate_when_same"]],
        color=[C_GREEN, C_GRAY],
        width=0.6,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["E[R] changes", "E[R] same"])
    ax.set_ylabel("metadata request rate")
    ax.set_title("(a) HAM val, c=0")
    ax.set_ylim(0, 1)

    bins_path = RAW / "phase5_request_bins.json"
    bins = json.loads(bins_path.read_text()) if bins_path.exists() else None

    ax = axes[1]
    if bins:
        xs = np.arange(len(bins["bin_labels"]))
        w = 0.38
        ax.bar(xs - w / 2, bins["ham_by_maxp"], w, color=C_BLUE, label="HAM val")
        ax.bar(xs + w / 2, bins["isic_by_maxp"], w, color=C_ORANGE, label="ISIC")
        ax.set_xticks(xs)
        ax.set_xticklabels(bins["bin_labels"], rotation=30, ha="right")
        ax.set_title("(b) by CNN max-p (4f-C)")
        ax.set_ylabel("request rate")
        ax.legend(frameon=False, fontsize=6)
        ax.set_ylim(0, 1)
    else:
        ax.text(0.5, 0.5, "run compute_request_bins.py", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(b) by max-p")
        ax.axis("off")

    ax = axes[2]
    if bins:
        xs = np.arange(len(bins["class_names"]))
        w = 0.38
        ax.bar(xs - w / 2, bins["ham_by_class"], w, color=C_BLUE, label="HAM val")
        ax.bar(xs + w / 2, bins["isic_by_class"], w, color=C_ORANGE, label="ISIC")
        ax.set_xticks(xs)
        ax.set_xticklabels(bins["class_names"], rotation=45, ha="right", fontsize=6)
        ax.set_title("(c) by true class (4f-C)")
        ax.set_ylabel("request rate")
        ax.legend(frameon=False, fontsize=6)
        ax.set_ylim(0, 1)
    else:
        ax.text(0.5, 0.5, "run compute_request_bins.py", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(c) by class")
        ax.axis("off")

    fig.suptitle("F4  When does the agent ask?", y=1.05)
    fig.tight_layout()
    save(fig, "F4_when_ask")


def f5_transfer(num):
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.9))
    # HAM vs ISIC for gated (ISIC only), fused, 4f-C at c=0.05
    c05 = num["T3_sequential"]["0.05"]

    def v(x):
        return x["mean"] if isinstance(x, dict) else x

    methods = ["fused_ddqn_4d", "phase4f_C"]
    labels = ["fused DDQN", "4f-C"]
    ham = [v(c05[m]["ham_net_R"]) for m in methods]
    isic = [v(c05[m]["isic_net_R"]) for m in methods]
    gated_isic = v(c05["gated"]["isic_net_R"])
    xs = np.arange(len(methods))
    w = 0.35
    ax.bar(xs - w / 2, ham, w, label="HAM val", color=C_BLUE, alpha=0.9)
    ax.bar(xs + w / 2, isic, w, label="ISIC", color=C_ORANGE, alpha=0.9)
    ax.axhline(gated_isic, color=C_GREEN, ls="--", lw=1, label=f"gated ISIC ({gated_isic:.3f})")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean net reward (c=0.05)")
    ax.set_title("F5  In-domain vs external (transfer gap)")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "F5_transfer")


def f6_learning_curves():
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.85))
    for tag, color, every in [("L0", C_BLUE, 1), ("L5", C_ORANGE, 1000)]:
        xs_all, ys_all = [], []
        for seed in range(5):
            hist = json.loads((RAW / f"phase4e_{tag}" / f"seed_{seed}" / "history.json").read_text())
            rows = [h for h in hist if "val_mean_reward" in h]
            if tag == "L0":
                # episodes of 100 lesions → decisions = (ep+1)*100
                x = [(h["episode"] + 1) * 100 for h in rows]
            else:
                x = [h["episode"] + 1 for h in rows]  # one lesion / ep
            y = [h["val_mean_reward"] for h in rows]
            ax.plot(x, y, color=color, alpha=0.25, lw=0.8)
            xs_all.append(x)
            ys_all.append(y)
        # mean curve on common grid (interpolate roughly via truncate to min length)
        n = min(len(y) for y in ys_all)
        Y = np.array([y[:n] for y in ys_all])
        X = np.array(xs_all[0][:n])
        ax.plot(X, Y.mean(0), color=color, lw=1.5, label=tag)
    ax.set_xlabel("training lesion decisions")
    ax.set_ylabel("HAM val mean reward")
    ax.set_title("F6  Learning curves (appendix)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "F6_learning_curves")


def main():
    setup_style()
    num = load_numbers()
    f1_ladder(num)
    f2_tradeoff(num)
    f3_netR_vs_cost(num)
    f4_when_ask(num)
    f5_transfer(num)
    f6_learning_curves()
    print("Done figures F1–F6")


if __name__ == "__main__":
    main()
