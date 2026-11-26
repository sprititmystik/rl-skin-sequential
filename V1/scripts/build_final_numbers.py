#!/usr/bin/env python3
"""Build results/final/numbers.json and tables T1–T4 from frozen run summaries."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "final"
TAB = OUT / "tables"


def load(p: Path):
    return json.loads(p.read_text())


def ms(d, key="mean"):
    if d is None:
        return None
    if isinstance(d, dict) and key in d:
        return d
    return d


def fmt(mean, std=None, digits=3):
    if mean is None:
        return "—"
    if std is None or std == 0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def with_ci95(d):
    """Attach normal-approx 95% CI from seed mean/std/n when values present."""
    if not isinstance(d, dict) or "mean" not in d:
        return d
    out = dict(d)
    vals = d.get("values")
    n = len(vals) if isinstance(vals, list) else d.get("n_seeds")
    std = d.get("std")
    if n and n >= 2 and std is not None:
        # t critical rough: 1.96 for n>=5, else 2.776 (n=3) / 4.303 (n=2)
        tcrit = {2: 12.706, 3: 4.303, 4: 3.182}.get(int(n), 2.776 if n < 5 else 1.96)
        if n >= 5:
            tcrit = 2.776 if n == 5 else 1.96  # n=5 → t_4,0.975≈2.776
        half = tcrit * float(std) / (n ** 0.5)
        out["ci95"] = [float(d["mean"] - half), float(d["mean"] + half)]
        out["n"] = int(n)
    elif "seed0_bootstrap_ci" in d:
        out["ci95"] = d["seed0_bootstrap_ci"]
        out["n"] = int(n) if n else 1
    return out


def git_short():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT.parent, text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    commit = git_short()

    p1 = load(RAW / "phase1_onestep_dqn" / "summary.json")
    ladder = load(RAW / "phase4e_ladder" / "summary.json")
    b_eval = load(RAW / "phase4b_seq_eval" / "summary.json")
    d_eval = load(RAW / "phase4d_isic_eval" / "summary.json")
    f_eval = load(RAW / "phase4f_eval" / "summary.json")
    b_ens = load(RAW / "phase6_idea_b_ensemble" / "summary.json")
    idea_a = load(RAW / "phase6_idea_a_residual_l5" / "summary.json")
    idea_c = load(RAW / "phase6_idea_c_domainrand_l5" / "summary.json")
    idea_ac = load(RAW / "phase6_idea_ac_residual_domainrand" / "summary.json")
    idea_e = load(RAW / "phase6_idea_e_reward_sensitivity" / "summary.json")
    indiff = load(RAW / "phase4b_c0_indifference" / "summary.json")
    t3_paired_path = RAW / "phase5_t3_paired.json"
    t3_paired = load(t3_paired_path) if t3_paired_path.exists() else None

    FOOTNOTE_T2 = (
        "T2 uses the released Barata ResNet-34 (ISIC ensemble state). "
        "Absolute numbers are not comparable to T3."
    )
    FOOTNOTE_T3 = (
        "T3 uses our out-of-fold ResNet-34s evaluated per fold. "
        "Absolute numbers are not comparable to T2 (released Barata ResNet-34 / ISIC ensemble state)."
    )

    # --- T1 reproduction ---
    paper = p1["paper_reference"]
    cnn = p1["cnn_test"]
    # Prefer 4e L0 (same setting, 5 seeds, full metrics) for RL reproduction row
    l0 = next(r for r in ladder["rungs"] if r["rung"] == "L0")
    t1 = {
        "paper_cnn": {
            "balanced_accuracy": paper["cnn_acc"],
            "mel_sensitivity": paper["cnn_mel_sens"],
            "bcc_sensitivity": paper["cnn_bcc_sens"],
            "source": "Barata et al. Nat Med 2023 (reported)",
        },
        "paper_rl": {
            "accuracy": paper["rl_acc"],
            "mel_sensitivity": paper["rl_mel_sens"],
            "bcc_sensitivity": paper["rl_bcc_sens"],
            "source": "Barata et al. Nat Med 2023 (reported)",
        },
        "our_cnn": {
            "balanced_accuracy": cnn["balanced_accuracy"],
            "mel_sensitivity": cnn["mel_sensitivity"],
            "bcc_sensitivity": cnn["bcc_sensitivity"],
            "mean_reward": cnn["mean_reward"],
            "run_id": "phase1_onestep_dqn/cnn_test",
            "n_seeds": 1,
        },
        "our_rl_L0": {
            "balanced_accuracy": l0["balanced_accuracy"],
            "mel_sensitivity": l0["mel_sensitivity"],
            "bcc_sensitivity": l0["bcc_sensitivity"],
            "mean_reward": l0["mean_reward"],
            "malignant_mismanagement": l0["malignant_mismanagement"],
            "run_id": "phase4e_L0",
            "n_seeds": l0["n_seeds"],
        },
    }

    # --- T2 ladder ---
    t2_rows = []
    for r in ladder["rungs"]:
        er = r.get("expected_reward", {})
        t2_rows.append(
            {
                "rung": r["rung"],
                "post_hoc": bool(r.get("post_hoc", False)),
                "n_seeds": r["n_seeds"],
                "mean_reward": with_ci95(r["mean_reward"]),
                "malignant_mismanagement": with_ci95(r["malignant_mismanagement"]),
                "mel_sensitivity": with_ci95(r["mel_sensitivity"]),
                "benign_false_alarm": with_ci95(r["benign_false_alarm"]),
                "balanced_accuracy": with_ci95(r["balanced_accuracy"]),
                "expected_reward_mean_reward": er.get("mean_reward"),
                "run_id": f"phase4e_{r['rung']}",
            }
        )
    # ensembles
    t2_rows.append(
        {
            "rung": "L5_ens_majority",
            "post_hoc": True,
            "n_seeds": 5,
            "mean_reward": {
                "mean": b_ens["l5"]["isic"]["mean_reward"],
                "std": 0.0,
                "values": [b_ens["l5"]["isic"]["mean_reward"]],
            },
            "malignant_mismanagement": {
                "mean": b_ens["l5"]["isic"]["malignant_mismanagement"],
                "std": 0.0,
            },
            "mel_sensitivity": {"mean": b_ens["l5"]["isic"]["mel_sensitivity"], "std": 0.0},
            "benign_false_alarm": {"mean": b_ens["l5"]["isic"]["benign_false_alarm"], "std": 0.0},
            "balanced_accuracy": {"mean": b_ens["l5"]["isic"]["balanced_accuracy"], "std": 0.0},
            "expected_reward_mean_reward": b_ens["l5"]["isic"]["expected_reward_mean_reward"],
            "run_id": "phase6_idea_b_ensemble/l5",
        }
    )

    # --- T3 sequential c=0.05/0.1/0.25 ---
    t3 = {}
    for c in ["0.05", "0.1", "0.25"]:
        bb = b_eval[c]
        dd = d_eval[c]
        ff = f_eval[c]
        row = {
            "never": {
                "isic_net_R": bb["never"]["mean_net_reward"],
                "isic_mism": bb["never"].get("malignant_mismanagement"),
                "meta_rate": 0.0,
            },
            "always": {
                "isic_net_R": bb["always"]["mean_net_reward"],
                "isic_mism": bb["always"].get("malignant_mismanagement"),
                "meta_rate": 1.0,
            },
            # Primary gated row = rate-matched to 4f-C (headline sequential agent).
            # Raw DDQN paired p still uses 4b's own matched gated (see paired_vs_gated).
            "gated": {
                "isic_net_R": ff["arms"]["c"]["gated_matched"]["mean_net_reward"],
                "isic_mism": ff["arms"]["c"]["gated_matched"].get("malignant_mismanagement"),
                "meta_rate": ff["arms"]["c"]["gated_matched"].get("metadata_request_rate"),
                "matched_to": "phase4f_C_val_meta_rate",
                "raw_ddqn_matched_gated_net_R": bb["gated_matched"]["mean_net_reward"],
            },
            "raw_ddqn_4b": {
                "isic_net_R": with_ci95(bb["agent_summary"]["mean_net_reward"]),
                "isic_mism": with_ci95(bb["agent_summary"]["malignant_mismanagement"]),
                "meta_rate": with_ci95(bb["agent_summary"]["metadata_request_rate"]),
                "n_seeds": int(bb["n_seeds"]),  # mid-cost / headline screen: n=3
                "paired_vs_gated_median_p": bb["paired_vs_gated"]["mean_net_reward"]["median_p"],
                "run_id": f"phase4b_seq_ddqn_c{c.replace('.', 'p') if c != '0.05' else '0p05'}",
            },
            "fused_ddqn_4d": {
                "isic_net_R": with_ci95(dd["fused"]["summary"]["mean_net_reward"]),
                "isic_mism": with_ci95(dd["fused"]["summary"]["malignant_mismanagement"]),
                "meta_rate": with_ci95(dd["fused"]["summary"]["metadata_request_rate"]),
                "n_seeds": len(dd["fused"]["summary"]["mean_net_reward"]["values"]),
                "run_id": f"phase4d_fused_ddqn_c{c.replace('.', 'p') if False else ''}",
            },
            "phase4f_C": {
                "isic_net_R": with_ci95(ff["arms"]["c"]["isic"]["mean_net_reward"]),
                "isic_mism": with_ci95(ff["arms"]["c"]["isic"]["malignant_mismanagement"]),
                "meta_rate": with_ci95(ff["arms"]["c"]["isic"]["metadata_request_rate"]),
                "ham_net_R": with_ci95(ff["arms"]["c"]["ham_val"]["mean_net_reward"]),
                "n_seeds": len(ff["arms"]["c"]["isic"]["mean_net_reward"]["values"]),
                "gated_matched_net_R": ff["arms"]["c"]["gated_matched"]["mean_net_reward"],
                "success_prereg": ff["arms"]["c"].get("success_prereg"),
                "run_id": f"phase4f_c_c{c.replace('.', 'p')}",
            },
        }
        # fix run ids
        tag = {"0.05": "0p05", "0.1": "0p1", "0.25": "0p25"}[c]
        row["raw_ddqn_4b"]["run_id"] = f"phase4b_seq_ddqn_c{tag}"
        row["fused_ddqn_4d"]["run_id"] = f"phase4d_fused_ddqn_c{tag}"
        row["phase4f_C"]["run_id"] = f"phase4f_c_c{tag}"
        if c == "0.05":
            row["phase4f_C_ensemble"] = {
                "isic_net_R": {
                    "mean": b_ens["phase4f_c_c0p05"]["isic"]["mean_net_reward"],
                    "std": 0.0,
                },
                "meta_rate": {
                    "mean": b_ens["phase4f_c_c0p05"]["isic"]["metadata_request_rate"],
                    "std": 0.0,
                },
                "isic_mism": {
                    "mean": b_ens["phase4f_c_c0p05"]["isic"]["malignant_mismanagement"],
                    "std": 0.0,
                },
                "method": b_ens["phase4f_c_c0p05"]["ham_val"]["chosen_method"],
                "n_seeds": b_ens["phase4f_c_c0p05"]["n_seeds"],
                "success_prereg": b_ens["phase4f_c_c0p05"]["success_prereg"],
                "run_id": "phase6_idea_b_ensemble/4fC",
            }
            # HAM val for 4d from train summary
            dsum = load(RAW / "phase4d_fused_ddqn_c0p05" / "summary.json")
            row["fused_ddqn_4d"]["ham_net_R"] = {
                "mean": float(np.mean([s["val"]["mean_net_reward"] for s in dsum["seeds"]])),
                "std": float(np.std([s["val"]["mean_net_reward"] for s in dsum["seeds"]], ddof=1)),
                "values": [s["val"]["mean_net_reward"] for s in dsum["seeds"]],
            }
        t3[c] = row

    if t3_paired is not None:
        t3["paired_tests_c0p05"] = t3_paired

    # --- T4 exploration ---
    t4 = [
        {
            "idea": "B",
            "description": "Seed ensemble L5 + 4f-C",
            "ham_freeze": "L5 majority; 4f-C majority (5-seed)",
            "isic_result": "PASS",
            "detail": {
                "L5_R": b_ens["l5"]["isic"]["mean_reward"],
                "L5_mism": b_ens["l5"]["isic"]["malignant_mismanagement"],
                "4fC_netR": b_ens["phase4f_c_c0p05"]["isic"]["mean_net_reward"],
            },
            "run_id": "phase6_idea_b_ensemble",
        },
        {
            "idea": "A",
            "description": "Residual Q on L5",
            "ham_freeze": f"λ={idea_a['residual_lambda']}",
            "isic_result": "FAIL" if not idea_a["success_prereg"] else "PASS",
            "detail": {
                "R": idea_a["isic_summary"]["mean_reward"],
                "mism": idea_a["isic_summary"]["malignant_mismanagement"],
                "er_agreement": idea_a["isic_er_agreement_mean"],
                "mean_abs_g": idea_a["isic_mean_abs_g"],
                "collapsed": idea_a["collapsed_to_er"],
            },
            "run_id": idea_a["run_id"],
            "n_seeds": 3,
        },
        {
            "idea": "C",
            "description": "Domain rand on released-model L5",
            "ham_freeze": "domain-rand train only",
            "isic_result": "FAIL" if not idea_c["success_prereg"] else "PASS",
            "detail": {
                "R": idea_c["isic_summary"]["mean_reward"],
                "mism": idea_c["isic_summary"]["malignant_mismanagement"],
            },
            "run_id": idea_c["run_id"],
            "n_seeds": 3,
        },
        {
            "idea": "A+C",
            "description": "Residual + domain rand",
            "ham_freeze": f"λ={idea_ac['residual_lambda']}",
            "isic_result": "FAIL" if not idea_ac["success_prereg"] else "PASS",
            "detail": {
                "R": idea_ac["isic_summary"]["mean_reward"],
                "mism": idea_ac["isic_summary"]["malignant_mismanagement"],
                "er_agreement": idea_ac["isic_er_agreement_mean"],
            },
            "run_id": idea_ac["run_id"],
            "n_seeds": 3,
        },
        {
            "idea": "E",
            "description": "L0 vs L5 under soft-MEL table",
            "ham_freeze": "n/a (robustness)",
            "isic_result": "robustness_ok",
            "detail": idea_e["comparison"],
            "run_id": "phase6_idea_e_reward_sensitivity",
            "n_seeds": 3,
        },
    ]

    numbers = {
        "meta": {
            "commit": commit,
            "phase": 5,
            "note": "Single source of truth for paper-quoted numbers. Regenerated by scripts/build_final_numbers.py",
        },
        "T1_reproduction": t1,
        "T2_ladder": {"rows": t2_rows, "paired": ladder["paired"], "footnote": FOOTNOTE_T2},
        "T3_sequential": {**t3, "footnote": FOOTNOTE_T3},
        "T4_exploration": t4,
        "aux": {
            "phase4b_c0_indifference": {
                "mean_request_rate_when_changes": indiff["mean_request_rate_when_changes"],
                "mean_request_rate_when_same": indiff["mean_request_rate_when_same"],
                "frac_val_decisions_change": indiff["frac_val_decisions_change"],
            },
            "L5_baseline_isic": {
                "mean_reward": next(r for r in ladder["rungs"] if r["rung"] == "L5")["mean_reward"],
                "malignant_mismanagement": next(r for r in ladder["rungs"] if r["rung"] == "L5")[
                    "malignant_mismanagement"
                ],
            },
            "ER_prior_corr_isic_R": next(r for r in ladder["rungs"] if r["rung"] == "L5")["expected_reward"][
                "mean_reward"
            ],
        },
    }
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2))

    # --- write CSV / TeX ---
    # T1
    t1_csv = TAB / "T1_reproduction.csv"
    with t1_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "bacc", "MEL_sens", "BCC_sens", "mean_R", "n"])
        w.writerow(["Paper CNN", paper["cnn_acc"], paper["cnn_mel_sens"], paper["cnn_bcc_sens"], "", ""])
        w.writerow(["Paper RL", paper["rl_acc"], paper["rl_mel_sens"], paper["rl_bcc_sens"], "", ""])
        w.writerow(
            [
                "Ours CNN",
                f"{cnn['balanced_accuracy']:.3f}",
                f"{cnn['mel_sensitivity']:.3f}",
                f"{cnn['bcc_sensitivity']:.3f}",
                f"{cnn['mean_reward']:.3f}",
                1,
            ]
        )
        w.writerow(
            [
                "Ours RL L0",
                fmt(l0["balanced_accuracy"]["mean"], l0["balanced_accuracy"]["std"]),
                fmt(l0["mel_sensitivity"]["mean"], l0["mel_sensitivity"]["std"]),
                fmt(l0["bcc_sensitivity"]["mean"], l0["bcc_sensitivity"]["std"]),
                fmt(l0["mean_reward"]["mean"], l0["mean_reward"]["std"]),
                l0["n_seeds"],
            ]
        )
    (TAB / "T1_reproduction.tex").write_text(
        "\\begin{tabular}{lcccc}\\hline\n"
        "Model & BAcc & MEL sens & BCC sens & mean R \\\\\\hline\n"
        f"Paper CNN & {paper['cnn_acc']:.3f} & {paper['cnn_mel_sens']:.3f} & {paper['cnn_bcc_sens']:.3f} & — \\\\\n"
        f"Paper RL & {paper['rl_acc']:.3f}$^*$ & {paper['rl_mel_sens']:.3f} & {paper['rl_bcc_sens']:.3f} & — \\\\\n"
        f"Ours CNN & {cnn['balanced_accuracy']:.3f} & {cnn['mel_sensitivity']:.3f} & {cnn['bcc_sensitivity']:.3f} & {cnn['mean_reward']:.3f} \\\\\n"
        f"Ours RL (L0) & {fmt(l0['balanced_accuracy']['mean'], l0['balanced_accuracy']['std'])} & "
        f"{fmt(l0['mel_sensitivity']['mean'], l0['mel_sensitivity']['std'])} & "
        f"{fmt(l0['bcc_sensitivity']['mean'], l0['bcc_sensitivity']['std'])} & "
        f"{fmt(l0['mean_reward']['mean'], l0['mean_reward']['std'])} \\\\\n"
        "\\hline\\end{tabular}\n"
        "\\footnotesize{$^*$paper reports accuracy, not balanced accuracy.}\n"
    )

    # T2
    t2_csv = TAB / "T2_ladder.csv"
    with t2_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rung", "mean_R", "mism", "MEL", "bFA", "bacc", "E_R", "post_hoc"])
        for r in t2_rows:
            w.writerow(
                [
                    r["rung"],
                    fmt(r["mean_reward"]["mean"], r["mean_reward"].get("std")),
                    fmt(r["malignant_mismanagement"]["mean"], r["malignant_mismanagement"].get("std")),
                    fmt(r["mel_sensitivity"]["mean"], r["mel_sensitivity"].get("std")),
                    fmt(r["benign_false_alarm"]["mean"], r["benign_false_alarm"].get("std")),
                    fmt(r["balanced_accuracy"]["mean"], r["balanced_accuracy"].get("std")),
                    f"{r['expected_reward_mean_reward']:.3f}" if r.get("expected_reward_mean_reward") else "",
                    r.get("post_hoc", False),
                ]
            )
        w.writerow([])
        w.writerow(["footnote", FOOTNOTE_T2])
    # paired snippet tex
    paired_lines = []
    for k, v in ladder["paired"].items():
        paired_lines.append(
            f"{k.replace('_', ' ')} & "
            f"{v['mean_reward']['mean_diff']:+.3f} ({v['mean_reward']['median_p']:.3f}) & "
            f"{v['malignant_mismanagement']['mean_diff']:+.3f} ({v['malignant_mismanagement']['median_p']:.3f}) \\\\"
        )
    (TAB / "T2_ladder.tex").write_text(
        "\\begin{tabular}{lcccccc}\\hline\n"
        "Rung & mean R & mism & MEL & bFA & bacc & E[R] \\\\\\hline\n"
        + "\n".join(
            f"{r['rung']} & {fmt(r['mean_reward']['mean'], r['mean_reward'].get('std'))} & "
            f"{fmt(r['malignant_mismanagement']['mean'], r['malignant_mismanagement'].get('std'))} & "
            f"{fmt(r['mel_sensitivity']['mean'], r['mel_sensitivity'].get('std'))} & "
            f"{fmt(r['benign_false_alarm']['mean'], r['benign_false_alarm'].get('std'))} & "
            f"{fmt(r['balanced_accuracy']['mean'], r['balanced_accuracy'].get('std'))} & "
            f"{r['expected_reward_mean_reward']:.3f} \\\\"
            for r in t2_rows
            if r["rung"].startswith("L") and "ens" not in r["rung"]
        )
        + "\n\\hline\\end{tabular}\n\n"
        "\\begin{tabular}{lcc}\\hline\nContrast & $\\Delta$R (med $p$) & $\\Delta$mism (med $p$) \\\\\\hline\n"
        + "\n".join(paired_lines)
        + "\n\\hline\\end{tabular}\n"
        f"\\footnotesize{{{FOOTNOTE_T2}}}\n"
    )

    # T3
    t3_csv = TAB / "T3_sequential.csv"
    with t3_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["c", "method", "ISIC_net_R", "ISIC_mism", "meta_rate", "HAM_net_R", "n_seeds"])
        for c, block in t3.items():
            if c == "paired_tests_c0p05" or not isinstance(block, dict):
                continue
            for name, m in block.items():
                if not isinstance(m, dict):
                    continue

                def g(obj, key):
                    v = obj.get(key)
                    if isinstance(v, dict):
                        return fmt(v.get("mean"), v.get("std"))
                    if isinstance(v, (int, float)):
                        return f"{v:.3f}"
                    return ""

                w.writerow(
                    [
                        c,
                        name,
                        g(m, "isic_net_R"),
                        g(m, "isic_mism"),
                        g(m, "meta_rate"),
                        g(m, "ham_net_R"),
                        m.get("n_seeds", ""),
                    ]
                )
        w.writerow([])
        w.writerow(["footnote", FOOTNOTE_T3])
        if t3_paired is not None:
            w.writerow([])
            w.writerow(["paired_contrast", "metric", "diff", "ci_low", "ci_high", "p"])
            for label, block in [
                ("ensemble_minus_gated", t3_paired["a_ensemble_minus_gated"]),
                ("gated_minus_never", t3_paired["b_gated_minus_never"]),
                ("4fc_minus_fused_seed", t3_paired["c_4fc_minus_fused_seed"]),
            ]:
                for metric, row in block.items():
                    w.writerow(
                        [
                            label,
                            metric,
                            f"{row['diff_estimate']:.6f}",
                            f"{row['ci_low']:.6f}",
                            f"{row['ci_high']:.6f}",
                            f"{row['p_value']:.6g}",
                        ]
                    )

    def cell(m, key):
        v = m.get(key)
        if isinstance(v, dict) and "mean" in v:
            return fmt(v["mean"], v.get("std"))
        if isinstance(v, (int, float)):
            return f"{v:.3f}"
        return "—"

    def paired_tex_row(name, metric, row):
        return (
            f"{name} & {metric} & "
            f"{row['diff_estimate']:+.3f} & "
            f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}] & "
            f"{row['p_value']:.3g} \\\\"
        )

    c05 = t3["0.05"]
    paired_tex = ""
    if t3_paired is not None:
        paired_tex = (
            "\n\\begin{tabular}{llccc}\\hline\n"
            "Contrast & Metric & $\\Delta$ & 95\\% CI & $p$ \\\\\\hline\n"
            + paired_tex_row(
                "4f-C ens.\u2212gated",
                "net R",
                t3_paired["a_ensemble_minus_gated"]["mean_net_reward"],
            )
            + "\n"
            + paired_tex_row(
                "4f-C ens.\u2212gated",
                "mism",
                t3_paired["a_ensemble_minus_gated"]["malignant_mismanagement"],
            )
            + "\n"
            + paired_tex_row(
                "gated\u2212never",
                "mism",
                t3_paired["b_gated_minus_never"]["malignant_mismanagement"],
            )
            + "\n"
            + paired_tex_row(
                "4f-C\u2212fused (n=5)",
                "net R",
                t3_paired["c_4fc_minus_fused_seed"]["mean_net_reward"],
            )
            + "\n"
            + paired_tex_row(
                "4f-C\u2212fused (n=5)",
                "mism",
                t3_paired["c_4fc_minus_fused_seed"]["malignant_mismanagement"],
            )
            + "\n\\hline\\end{tabular}\n"
        )

    (TAB / "T3_sequential.tex").write_text(
        "\\begin{tabular}{lcccc}\\hline\n"
        "Method (c=0.05) & ISIC net R & mism & meta rate & HAM net R \\\\\\hline\n"
        f"Never & {cell(c05['never'],'isic_net_R')} & {cell(c05['never'],'isic_mism')} & 0 & — \\\\\n"
        f"Always & {cell(c05['always'],'isic_net_R')} & {cell(c05['always'],'isic_mism')} & 1 & — \\\\\n"
        f"Gated & {cell(c05['gated'],'isic_net_R')} & {cell(c05['gated'],'isic_mism')} & {cell(c05['gated'],'meta_rate')} & — \\\\\n"
        f"Raw DDQN (4b, $n$=3) & {cell(c05['raw_ddqn_4b'],'isic_net_R')} & {cell(c05['raw_ddqn_4b'],'isic_mism')} & {cell(c05['raw_ddqn_4b'],'meta_rate')} & — \\\\\n"
        f"Fused DDQN (4d, $n$=5) & {cell(c05['fused_ddqn_4d'],'isic_net_R')} & {cell(c05['fused_ddqn_4d'],'isic_mism')} & {cell(c05['fused_ddqn_4d'],'meta_rate')} & {cell(c05['fused_ddqn_4d'],'ham_net_R')} \\\\\n"
        f"4f-C ($n$=5) & {cell(c05['phase4f_C'],'isic_net_R')} & {cell(c05['phase4f_C'],'isic_mism')} & {cell(c05['phase4f_C'],'meta_rate')} & {cell(c05['phase4f_C'],'ham_net_R')} \\\\\n"
        f"4f-C ensemble ($n$=5) & {cell(c05['phase4f_C_ensemble'],'isic_net_R')} & {cell(c05['phase4f_C_ensemble'],'isic_mism')} & {cell(c05['phase4f_C_ensemble'],'meta_rate')} & — \\\\\n"
        "\\hline\\end{tabular}\n"
        + paired_tex
        + f"\\footnotesize{{{FOOTNOTE_T3}}}\n"
    )

    # T4
    t4_csv = TAB / "T4_exploration.csv"
    with t4_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idea", "description", "result", "run_id"])
        for r in t4:
            w.writerow([r["idea"], r["description"], r["isic_result"], r["run_id"]])
    (TAB / "T4_exploration.tex").write_text(
        "\\begin{tabular}{lll}\\hline\nIdea & Description & Pre-reg result \\\\\\hline\n"
        + "\n".join(f"{r['idea']} & {r['description']} & {r['isic_result']} \\\\" for r in t4)
        + "\n\\hline\\end{tabular}\n"
    )

    print("Wrote", OUT / "numbers.json")
    print("Tables:", list(TAB.glob("T*")))
    # print headline T2/T3 for report
    print("\n=== T2 primary ===")
    for r in t2_rows:
        if r["rung"] in ("L0", "L5", "L6", "L5_ens_majority"):
            print(r["rung"], fmt(r["mean_reward"]["mean"], r["mean_reward"].get("std")),
                  "mism", fmt(r["malignant_mismanagement"]["mean"], r["malignant_mismanagement"].get("std")))
    print("\n=== T3 c=0.05 ===")
    for name in ["never", "gated", "raw_ddqn_4b", "fused_ddqn_4d", "phase4f_C", "phase4f_C_ensemble"]:
        ns = c05[name].get("n_seeds", "")
        print(name, cell(c05[name], "isic_net_R"), "mism", cell(c05[name], "isic_mism"), f"n={ns}")
    if t3_paired is not None:
        print("\n=== T3 paired tests (c=0.05) ===")
        for label, block in [
            ("(a) ens−gated", t3_paired["a_ensemble_minus_gated"]),
            ("(b) gated−never", t3_paired["b_gated_minus_never"]),
            ("(c) 4fC−fused", t3_paired["c_4fc_minus_fused_seed"]),
        ]:
            for metric, row in block.items():
                print(
                    f"{label} {metric}: Δ={row['diff_estimate']:+.4f} "
                    f"CI=[{row['ci_low']:+.4f},{row['ci_high']:+.4f}] p={row['p_value']:.4g}"
                )


if __name__ == "__main__":
    main()
