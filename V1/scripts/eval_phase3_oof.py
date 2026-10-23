#!/usr/bin/env python3
"""Phase 3 OOF matched baselines + refer rules + unc/refer DQN (Phase-2 reporting)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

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
from src.rewards import (
    DIAGNOSIS_REWARD_TABLE,
    REFER_ACTION,
    reward_table_with_refer,
)


def fmt_ci(d: dict) -> str:
    return f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def fmt_ms(summary: dict, key: str) -> str:
    d = summary[key]
    return f"{d['mean']:.3f} ± {d['std']:.3f}"


@torch.no_grad()
def dqn_per_seed(ckpt_dir: Path, states: np.ndarray, n_features: int, n_actions: int, device):
    stacks = []
    for sd in sorted(ckpt_dir.glob("seed_*")):
        q = QNetwork(n_features=n_features, n_classes=0, n_actions=n_actions, dropout=0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        chunks = []
        for i in range(0, len(states), 256):
            s = torch.tensor(states[i : i + 256], dtype=torch.float32, device=device)
            chunks.append(torch.argmax(q(s), dim=1).cpu().numpy())
        stacks.append(np.concatenate(chunks))
    return np.stack(stacks, axis=0)


def median_paired(y_true, pred_a, pred_b_stack, n_boot, seed, reward_table=None):
    """Pair det preds (or list) vs each probs-only seed; median p."""
    per = []
    for s in range(pred_b_stack.shape[0]):
        a = pred_a[s] if isinstance(pred_a, (list, tuple)) else pred_a
        # wrap metrics that need reward table via evaluate isn't in SCALAR — use paired on SCALAR
        per.append(
            paired_bootstrap_metrics(y_true, a, pred_b_stack[s], n_boot=n_boot, seed=seed + s)
        )
    out = {"per_seed": per, "median_p": {}, "median_diff": {}}
    for m in SCALAR_METRICS:
        out["median_p"][m] = float(np.median([r[m]["p_value"] for r in per]))
        out["median_diff"][m] = float(np.median([r[m]["diff_estimate"] for r in per]))
    return out


def tune_entropy_tau(probs, labels, entropy, table, refer_reward, grid):
    best = {"tau": None, "val_mean_reward": -np.inf}
    history = []
    ref_table = reward_table_with_refer(refer_reward)
    for tau in grid:
        pred = entropy_then_expected_reward(probs, entropy, tau, table=table, refer_action=REFER_ACTION)
        m = evaluate_predictions(labels, pred, reward_table=ref_table)
        history.append({"tau": float(tau), "val_mean_reward": m["mean_reward"], "refer_rate": m["refer_rate"]})
        if m["mean_reward"] > best["val_mean_reward"]:
            best = {
                "tau": float(tau),
                "val_mean_reward": m["mean_reward"],
                "refer_rate": m["refer_rate"],
                "metrics": m,
            }
    best["grid"] = [float(x) for x in grid]
    best["n_configs"] = len(grid)
    best["history"] = history
    return best


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham")
    test = load_oof_bundle("isic_test")
    assert ham.lesion_ids is not None
    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)

    out = ROOT / "results" / "raw" / "phase3_oof_eval"
    out.mkdir(parents=True, exist_ok=True)

    refer_reward = -1.0
    ref_table = reward_table_with_refer(refer_reward)
    n_boot, boot_seed = 2000, 0

    # --- weight tuning: ORIGINAL pre-specified grid only ---
    mal_grid = (0.5, 1.0, 2.0, 4.0, 8.0)
    ben_grid = (0.5, 1.0, 2.0)
    tune = tune_class_weights(
        ham.probs[val_idx],
        ham.labels[val_idx],
        malignant_grid=mal_grid,
        benign_grid=ben_grid,
    )
    (out / "weight_tuning.json").write_text(json.dumps(tune, indent=2))

    # --- entropy τ grid (HAM OOF val) ---
    tau_grid = np.linspace(0.05, 2.0, 40)
    tau_tune = tune_entropy_tau(
        ham.probs[val_idx],
        ham.labels[val_idx],
        ham.pred_entropy[val_idx],
        DIAGNOSIS_REWARD_TABLE,
        refer_reward,
        tau_grid,
    )
    (out / "entropy_tau_tuning.json").write_text(json.dumps(tau_tune, indent=2))

    # --- deterministic preds on ISIC ---
    preds = {
        "oof_cnn": test.probs.argmax(1),
        "expected_reward": expected_reward_predict(test.probs, DIAGNOSIS_REWARD_TABLE),
        "weighted_probs": weighted_prob_predict(test.probs, np.array(tune["weights"])),
        "expected_reward_refer": expected_reward_with_refer(
            test.probs, ref_table, REFER_ACTION, refer_reward
        ),
        "entropy_threshold_refer": entropy_then_expected_reward(
            test.probs, test.pred_entropy, tau_tune["tau"], DIAGNOSIS_REWARD_TABLE, REFER_ACTION
        ),
    }
    tables = {
        "oof_cnn": DIAGNOSIS_REWARD_TABLE,
        "expected_reward": DIAGNOSIS_REWARD_TABLE,
        "weighted_probs": DIAGNOSIS_REWARD_TABLE,
        "expected_reward_refer": ref_table,
        "entropy_threshold_refer": ref_table,
    }

    det_point = {
        m: evaluate_predictions(test.labels, preds[m], reward_table=tables[m]) for m in preds
    }
    det_cis = {m: bootstrap_metrics(test.labels, preds[m], n_boot=n_boot, seed=boot_seed) for m in preds}

    # --- RL stacks ---
    po_dir = ROOT / "results" / "raw" / "phase3_oof_probs_only"
    ur_dir = ROOT / "results" / "raw" / "phase3b_oof_unc_refer"
    po_stack = dqn_per_seed(po_dir, test.states_probs, 7, 7, device)
    ur_stack = dqn_per_seed(ur_dir, test.states_probs_unc, 9, 8, device)

    po_rows, po_cis = [], []
    ur_rows, ur_cis = [], []
    for s in range(po_stack.shape[0]):
        po_rows.append(evaluate_predictions(test.labels, po_stack[s], reward_table=DIAGNOSIS_REWARD_TABLE))
        po_cis.append(bootstrap_metrics(test.labels, po_stack[s], n_boot=n_boot, seed=boot_seed + s))
    for s in range(ur_stack.shape[0]):
        ur_rows.append(evaluate_predictions(test.labels, ur_stack[s], reward_table=ref_table))
        ur_cis.append(bootstrap_metrics(test.labels, ur_stack[s], n_boot=n_boot, seed=boot_seed + s))

    # sensitivity runs if present
    sens = {}
    for tag, rid, rr in (
        ("refer_m0p5", "phase3b_oof_unc_refer_rm0p5", -0.5),
        ("refer_0", "phase3b_oof_unc_refer_r0", 0.0),
    ):
        d = ROOT / "results" / "raw" / rid
        if not d.exists():
            continue
        stack = dqn_per_seed(d, test.states_probs_unc, 9, 8, device)
        tab = reward_table_with_refer(rr)
        rows = [evaluate_predictions(test.labels, stack[s], reward_table=tab) for s in range(stack.shape[0])]
        sens[tag] = {"refer_reward": rr, "summary": summarize_metrics(rows), "seeds": rows}

    # paired vs probs-only and vs entropy baseline (4b)
    paired_vs_po = {}
    for m in preds:
        paired_vs_po[m] = median_paired(test.labels, preds[m], po_stack, n_boot, boot_seed)
    paired_vs_po["unc_refer_dqn"] = median_paired(
        test.labels, [ur_stack[s] for s in range(ur_stack.shape[0])], po_stack, n_boot, boot_seed
    )

    paired_vs_4b = {}
    base4b = preds["entropy_threshold_refer"]
    for m in ("oof_cnn", "expected_reward", "weighted_probs", "expected_reward_refer"):
        paired_vs_4b[m] = paired_bootstrap_metrics(
            test.labels, preds[m], base4b, n_boot=n_boot, seed=boot_seed
        )
    # RL vs 4b: each seed vs same 4b preds → median p
    paired_vs_4b["probs_only_dqn"] = median_paired(
        test.labels, base4b, po_stack, n_boot, boot_seed
    )
    # invert: we want method - 4b; median_paired does a - b_stack. For det vs each seed of RL
    # For RL vs 4b: pair each RL seed against fixed 4b
    per_ur = [
        paired_bootstrap_metrics(test.labels, ur_stack[s], base4b, n_boot=n_boot, seed=boot_seed + s)
        for s in range(ur_stack.shape[0])
    ]
    paired_vs_4b["unc_refer_dqn"] = {
        "per_seed": per_ur,
        "median_p": {m: float(np.median([r[m]["p_value"] for r in per_ur])) for m in SCALAR_METRICS},
        "median_diff": {
            m: float(np.median([r[m]["diff_estimate"] for r in per_ur])) for m in SCALAR_METRICS
        },
    }
    per_po = [
        paired_bootstrap_metrics(test.labels, po_stack[s], base4b, n_boot=n_boot, seed=boot_seed + s)
        for s in range(po_stack.shape[0])
    ]
    paired_vs_4b["probs_only_dqn"] = {
        "per_seed": per_po,
        "median_p": {m: float(np.median([r[m]["p_value"] for r in per_po])) for m in SCALAR_METRICS},
        "median_diff": {
            m: float(np.median([r[m]["diff_estimate"] for r in per_po])) for m in SCALAR_METRICS
        },
    }

    summary = {
        "refer_reward_primary": refer_reward,
        "weight_tuning": {
            "grid": "original pre-specified malignant{0.5..8}×benign{0.5,1,2}",
            "n_configurations": tune["n_configurations"],
            "best_weights": tune["weight_by_class"],
            "val_mean_reward": tune["val_mean_reward"],
        },
        "entropy_tau_tuning": {
            "tau": tau_tune["tau"],
            "val_mean_reward": tau_tune["val_mean_reward"],
            "grid": tau_tune["grid"],
            "n_configs": tau_tune["n_configs"],
        },
        "deterministic": {"point": det_point, "bootstrap_cis": det_cis},
        "probs_only_dqn": {
            "summary": summarize_metrics(po_rows),
            "seeds": po_rows,
            "seed_bootstrap_cis": po_cis,
        },
        "unc_refer_dqn": {
            "summary": summarize_metrics(ur_rows),
            "seeds": ur_rows,
            "seed_bootstrap_cis": ur_cis,
            "refer_reward": refer_reward,
        },
        "sensitivity_refer_reward": sens,
        "paired_vs_probs_only_dqn": paired_vs_po,
        "paired_vs_entropy_threshold_refer": paired_vs_4b,
        "reporting": "RL primary=per-seed mean±SD; paired=matched seeds / median p",
        "td_note": "Phase3 DQNs use standard terminal y=r; Phase1 reproduction unchanged",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    keys = list(SCALAR_METRICS.keys())
    lines = ["# PRIMARY"]
    lines.append("method\t" + "\t".join(keys))
    for m in (
        "oof_cnn",
        "expected_reward",
        "weighted_probs",
        "expected_reward_refer",
        "entropy_threshold_refer",
    ):
        lines.append(m + "\t" + "\t".join(fmt_ci(det_cis[m][k]) for k in keys))
    lines.append(
        "probs_only_dqn\t" + "\t".join(fmt_ms(summary["probs_only_dqn"]["summary"], k) for k in keys)
    )
    lines.append(
        "unc_refer_dqn\t" + "\t".join(fmt_ms(summary["unc_refer_dqn"]["summary"], k) for k in keys)
    )
    (out / "table_primary.tsv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
