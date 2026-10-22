#!/usr/bin/env python3
"""Phase 2: cost-sensitive baselines vs CNN and Phase-1 DQNs on ISIC test.

PRIMARY RL numbers = per-seed mean ± SD (each seed scored separately; each seed's
bootstrap CI saved). Majority vote is a labelled SECONDARY row ("5-seed ensemble").
Paired tests vs probs-only DQN use matched seeds (seed i vs seed i) where both are
stochastic; deterministic methods are paired against each probs-only seed and we
report the median p across seeds.
"""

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
    summarize_metrics,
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
def dqn_predict_stack(
    ckpt_dir: Path, states: np.ndarray, n_features: int, n_classes: int, device: torch.device
) -> np.ndarray:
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
    return np.stack(preds, axis=0)


def fmt_mean_sd(summary: dict, key: str) -> str:
    d = summary[key]
    return f"{d['mean']:.3f} ± {d['std']:.3f}"


def fmt_ci(d: dict) -> str:
    return f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def median_paired(
    y_true: np.ndarray,
    pred_a: np.ndarray | list[np.ndarray],
    pred_b_stack: np.ndarray,
    n_boot: int,
    boot_seed: int,
) -> dict:
    """Pair deterministic `pred_a` (or per-seed list) against each probs-only seed; median p."""
    n_seeds = pred_b_stack.shape[0]
    per_seed = []
    for s in range(n_seeds):
        a = pred_a[s] if isinstance(pred_a, list) else pred_a
        per_seed.append(
            paired_bootstrap_metrics(
                y_true, a, pred_b_stack[s], n_boot=n_boot, seed=boot_seed + s
            )
        )
    out: dict = {"per_seed": per_seed, "median_p": {}, "median_diff": {}}
    for metric in SCALAR_METRICS:
        ps = [r[metric]["p_value"] for r in per_seed]
        diffs = [r[metric]["diff_estimate"] for r in per_seed]
        out["median_p"][metric] = float(np.median(ps))
        out["median_diff"][metric] = float(np.median(diffs))
    return out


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

    # --- deterministic predictions ---
    preds_det: dict[str, np.ndarray] = {
        "cnn": test.probs.argmax(1),
        "expected_reward": expected_reward_predict(test.probs),
    }

    tune = tune_class_weights(
        ham.probs[val_idx],
        ham.labels[val_idx],
        malignant_grid=tuple(cfg["malignant_grid"]),
        benign_grid=tuple(cfg["benign_grid"]),
    )
    (out / "weight_tuning.json").write_text(json.dumps(tune, indent=2))
    preds_det["weighted_probs"] = weighted_prob_predict(test.probs, np.array(tune["weights"]))

    probs_stack = dqn_predict_stack(
        ROOT / "results" / "raw" / cfg["probs_only_run"],
        test.probs.astype(np.float32),
        n_features=7,
        n_classes=0,
        device=device,
    )
    barata_stack = dqn_predict_stack(
        ROOT / "results" / "raw" / cfg["barata_run"],
        test_states_rescaled,
        n_features=512,
        n_classes=7,
        device=device,
    )

    n_boot = int(cfg["n_boot"])
    boot_seed = int(cfg["bootstrap_seed"])
    n_seeds = probs_stack.shape[0]
    assert barata_stack.shape[0] == n_seeds

    # --- per-seed RL (PRIMARY) ---
    rl_primary: dict[str, dict] = {}
    for name, stack in (
        ("probs_only_dqn", probs_stack),
        ("barata_rescaled_dqn", barata_stack),
    ):
        seed_rows = []
        seed_cis = []
        for s in range(n_seeds):
            m = evaluate_predictions(test.labels, stack[s])
            cis = bootstrap_metrics(test.labels, stack[s], n_boot=n_boot, seed=boot_seed + s)
            seed_rows.append({"seed": s, **{k: m[k] for k in SCALAR_METRICS}})
            seed_cis.append({"seed": s, **cis})
        rl_primary[name] = {
            "seeds": seed_rows,
            "seed_bootstrap_cis": seed_cis,
            "summary": summarize_metrics(seed_rows),
        }

    # --- deterministic point + CI ---
    det_point = {m: evaluate_predictions(test.labels, preds_det[m]) for m in preds_det}
    det_cis = {
        m: bootstrap_metrics(test.labels, preds_det[m], n_boot=n_boot, seed=boot_seed)
        for m in preds_det
    }

    # --- secondary: 5-seed ensemble (majority vote) ---
    ensemble = {
        "probs_only_dqn_5seed_ensemble": majority_vote(probs_stack),
        "barata_rescaled_dqn_5seed_ensemble": majority_vote(barata_stack),
    }
    ens_point = {m: evaluate_predictions(test.labels, ensemble[m]) for m in ensemble}
    ens_cis = {
        m: bootstrap_metrics(test.labels, ensemble[m], n_boot=n_boot, seed=boot_seed)
        for m in ensemble
    }

    # --- paired vs probs-only: matched seeds / median p ---
    paired: dict[str, dict] = {}
    for m in preds_det:
        paired[m] = median_paired(test.labels, preds_det[m], probs_stack, n_boot, boot_seed)
    # barata seed i vs probs-only seed i
    paired["barata_rescaled_dqn"] = median_paired(
        test.labels, [barata_stack[s] for s in range(n_seeds)], probs_stack, n_boot, boot_seed
    )

    summary = {
        "run_id": cfg["run_id"],
        "n_test": int(len(test.labels)),
        "reporting": {
            "rl_primary": "per-seed mean ± SD; each seed has its own lesion bootstrap CI",
            "rl_secondary": "5-seed majority-vote ensemble (labelled)",
            "paired_tests": "matched seeds (i vs i) or det vs each probs-only seed; report median p",
            "malignant_mismanagement": "true {mel,bcc,akiec} predicted benign only",
        },
        "weight_tuning": {
            "n_configurations": tune["n_configurations"],
            "malignant_grid": tune["malignant_grid"],
            "benign_grid": tune["benign_grid"],
            "best_weights": tune["weight_by_class"],
            "val_mean_reward": tune["val_mean_reward"],
            "note": "val reward on HAM cached probs; test is ISIC — gap is HAM→ISIC shift, not test overfitting",
        },
        "deterministic": {"point_metrics": det_point, "bootstrap_cis": det_cis},
        "rl_primary_per_seed": rl_primary,
        "rl_secondary_5seed_ensemble": {"point_metrics": ens_point, "bootstrap_cis": ens_cis},
        "paired_vs_probs_only_dqn": paired,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # human-readable tables
    keys = list(SCALAR_METRICS.keys())
    lines = ["# PRIMARY (RL = per-seed mean ± SD; deterministic = point [CI])"]
    lines.append("method\t" + "\t".join(keys))
    for m in ("cnn", "expected_reward", "weighted_probs"):
        cells = [fmt_ci(det_cis[m][k]) for k in keys]
        lines.append(m + "\t" + "\t".join(cells))
    for m in ("probs_only_dqn", "barata_rescaled_dqn"):
        cells = [fmt_mean_sd(rl_primary[m]["summary"], k) for k in keys]
        lines.append(m + "\t" + "\t".join(cells))
    lines.append("")
    lines.append("# SECONDARY (5-seed ensemble majority vote) estimate [CI]")
    lines.append("method\t" + "\t".join(keys))
    for m in ensemble:
        cells = [fmt_ci(ens_cis[m][k]) for k in keys]
        lines.append(m + "\t" + "\t".join(cells))
    (out / "table_primary.tsv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(
        f"\nWeight configurations: {tune['n_configurations']}, "
        f"best val R: {tune['val_mean_reward']:.3f}, "
        f"weights: {tune['weight_by_class']}"
    )
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/eval_phase2_baselines.py configs/phase2_baselines.yaml")
        sys.exit(1)
    main(sys.argv[1])
