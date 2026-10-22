#!/usr/bin/env python3
"""Phase 2: cost-sensitive baselines vs CNN and Phase-1 DQNs on ISIC test."""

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
    expected_reward_predict,
    tune_class_weights,
    weighted_prob_predict,
)
from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle
from src.evaluation.metrics import (
    SCALAR_METRICS,
    bootstrap_metrics,
    evaluate_predictions,
    paired_bootstrap_metrics,
)


def majority_vote(pred_stack: np.ndarray) -> np.ndarray:
    """pred_stack: (S, N) → (N,) majority label; ties → lowest index."""
    n = pred_stack.shape[1]
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        counts = np.bincount(pred_stack[:, i], minlength=7)
        out[i] = int(np.argmax(counts))
    return out


@torch.no_grad()
def dqn_predict(ckpt_dir: Path, states: np.ndarray, n_features: int, n_classes: int, device: torch.device) -> np.ndarray:
    seeds = sorted(ckpt_dir.glob("seed_*"))
    preds = []
    for sd in seeds:
        q = QNetwork(n_features=n_features, n_classes=n_classes, n_actions=7, dropout=0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        chunks = []
        for i in range(0, len(states), 256):
            s = torch.tensor(states[i : i + 256], dtype=torch.float32, device=device)
            chunks.append(torch.argmax(q(s), dim=1).cpu().numpy())
        preds.append(np.concatenate(chunks))
    stack = np.stack(preds, axis=0)
    return majority_vote(stack), stack


def fmt_ci(d: dict) -> str:
    return f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = ROOT / "results" / "raw" / cfg["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(Path(config_path).read_text())

    ham = load_ham_skin_rl_bundle()
    train_idx, val_idx = lesion_level_split(
        ham.lesion_ids, ham.labels, val_fraction=cfg["val_fraction"], seed=cfg["split_seed"]
    )
    test = load_isic_test_bundle()
    scale = float(cfg["isic_feature_scale"])
    test_states_rescaled = np.concatenate(
        [test.features * scale, test.probs], axis=1
    ).astype(np.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # --- predictions ---
    preds: dict[str, np.ndarray] = {}
    preds["cnn"] = test.probs.argmax(1)

    preds["expected_reward"] = expected_reward_predict(test.probs)

    tune = tune_class_weights(
        ham.probs[val_idx],
        ham.labels[val_idx],
        malignant_grid=tuple(cfg["malignant_grid"]),
        benign_grid=tuple(cfg["benign_grid"]),
    )
    (out / "weight_tuning.json").write_text(json.dumps(tune, indent=2))
    preds["weighted_probs"] = weighted_prob_predict(test.probs, np.array(tune["weights"]))

    probs_vote, probs_stack = dqn_predict(
        ROOT / "results" / "raw" / cfg["probs_only_run"],
        test.probs.astype(np.float32),
        n_features=7,
        n_classes=0,
        device=device,
    )
    preds["probs_only_dqn"] = probs_vote

    barata_vote, barata_stack = dqn_predict(
        ROOT / "results" / "raw" / cfg["barata_run"],
        test_states_rescaled,
        n_features=512,
        n_classes=7,
        device=device,
    )
    preds["barata_rescaled_dqn"] = barata_vote

    n_boot = int(cfg["n_boot"])
    boot_seed = int(cfg["bootstrap_seed"])

    methods_order = [
        "cnn",
        "expected_reward",
        "weighted_probs",
        "probs_only_dqn",
        "barata_rescaled_dqn",
    ]

    point = {m: evaluate_predictions(test.labels, preds[m]) for m in methods_order}
    cis = {
        m: bootstrap_metrics(test.labels, preds[m], n_boot=n_boot, seed=boot_seed)
        for m in methods_order
    }

    # paired vs probs-only DQN
    ref = "probs_only_dqn"
    paired = {
        m: paired_bootstrap_metrics(
            test.labels, preds[m], preds[ref], n_boot=n_boot, seed=boot_seed
        )
        for m in methods_order
        if m != ref
    }

    # per-seed RL metrics (for transparency)
    per_seed = {"probs_only_dqn": [], "barata_rescaled_dqn": []}
    for s in range(probs_stack.shape[0]):
        per_seed["probs_only_dqn"].append(evaluate_predictions(test.labels, probs_stack[s]))
    for s in range(barata_stack.shape[0]):
        per_seed["barata_rescaled_dqn"].append(evaluate_predictions(test.labels, barata_stack[s]))

    summary = {
        "run_id": cfg["run_id"],
        "n_test": int(len(test.labels)),
        "weight_tuning": {
            "n_sweeps": tune["n_sweeps"],
            "malignant_grid": tune["malignant_grid"],
            "benign_grid": tune["benign_grid"],
            "best_weights": tune["weight_by_class"],
            "val_mean_reward": tune["val_mean_reward"],
        },
        "point_metrics": point,
        "bootstrap_cis": cis,
        "paired_vs_probs_only_dqn": paired,
        "per_seed_rl": per_seed,
        "note": "RL aggregate preds = majority vote over 5 seeds; CIs are lesion bootstrap on that vote.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # human-readable table
    keys = list(SCALAR_METRICS.keys())
    lines = ["method\t" + "\t".join(keys)]
    for m in methods_order:
        cells = [fmt_ci(cis[m][k]) for k in keys]
        lines.append(m + "\t" + "\t".join(cells))
    (out / "table_cis.tsv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nWeight sweeps:", tune["n_sweeps"], "best val R:", tune["val_mean_reward"])
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/eval_phase2_baselines.py configs/phase2_baselines.yaml")
        sys.exit(1)
    main(sys.argv[1])
