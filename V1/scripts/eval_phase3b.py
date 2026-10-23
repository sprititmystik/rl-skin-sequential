#!/usr/bin/env python3
"""Phase 3b: OOF CNN / expected-reward / entropy-refer / DQN comparison on ISIC."""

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
from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.evaluation.metrics import (
    SCALAR_METRICS,
    bootstrap_metrics,
    evaluate_predictions,
    summarize_metrics,
)
from src.rewards import DIAGNOSIS_REWARD_TABLE, DIAGNOSIS_REWARD_TABLE_WITH_REFER, REFER_ACTION


def entropy_threshold_refer(probs: np.ndarray, entropy: np.ndarray, tau: float) -> np.ndarray:
    pred = probs.argmax(1)
    pred = pred.copy()
    pred[entropy >= tau] = REFER_ACTION
    return pred


def tune_entropy_tau(probs_val, labels_val, entropy_val, grid) -> dict:
    best = {"tau": None, "val_mean_reward": -np.inf}
    for tau in grid:
        pred = entropy_threshold_refer(probs_val, entropy_val, tau)
        m = evaluate_predictions(labels_val, pred, reward_table=DIAGNOSIS_REWARD_TABLE_WITH_REFER)
        if m["mean_reward"] > best["val_mean_reward"]:
            best = {"tau": float(tau), "val_mean_reward": m["mean_reward"], "val_metrics": m}
    return best


@torch.no_grad()
def dqn_stack(ckpt_dir: Path, states: np.ndarray, n_features: int, n_actions: int, device) -> np.ndarray:
    preds = []
    for sd in sorted(ckpt_dir.glob("seed_*")):
        q = QNetwork(n_features=n_features, n_classes=0, n_actions=n_actions, dropout=0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        chunks = []
        for i in range(0, len(states), 256):
            s = torch.tensor(states[i : i + 256], dtype=torch.float32, device=device)
            chunks.append(torch.argmax(q(s), dim=1).cpu().numpy())
        preds.append(np.concatenate(chunks))
    return np.stack(preds, axis=0)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham")
    test = load_oof_bundle("isic_test")
    assert ham.lesion_ids is not None
    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, val_fraction=0.2, seed=111)

    out = ROOT / "results" / "raw" / "phase3b_eval"
    out.mkdir(parents=True, exist_ok=True)

    # baselines
    cnn_pred = test.probs.argmax(1)
    exp7 = expected_reward_predict(test.probs, table=DIAGNOSIS_REWARD_TABLE)
    exp8 = expected_reward_predict(test.probs, table=DIAGNOSIS_REWARD_TABLE_WITH_REFER)

    tau_grid = list(np.linspace(0.2, 1.8, 33))
    tune = tune_entropy_tau(
        ham.probs[val_idx], ham.labels[val_idx], ham.pred_entropy[val_idx], tau_grid
    )
    ent_pred = entropy_threshold_refer(test.probs, test.pred_entropy, tune["tau"])

    probs_only_dir = ROOT / "results" / "raw" / "phase3b_oof_probs_only"
    unc_dir = ROOT / "results" / "raw" / "phase3b_oof_unc_refer"
    po_stack = dqn_stack(probs_only_dir, test.states_probs, 7, 7, device)
    ur_stack = dqn_stack(unc_dir, test.states_probs_unc, 9, 8, device)

    methods = {
        "oof_cnn": (cnn_pred, DIAGNOSIS_REWARD_TABLE),
        "expected_reward_7": (exp7, DIAGNOSIS_REWARD_TABLE),
        "expected_reward_8_refer": (exp8, DIAGNOSIS_REWARD_TABLE_WITH_REFER),
        "entropy_threshold_refer": (ent_pred, DIAGNOSIS_REWARD_TABLE_WITH_REFER),
    }

    point = {}
    cis = {}
    for name, (pred, table) in methods.items():
        point[name] = evaluate_predictions(test.labels, pred, reward_table=table)
        # bootstrap mean_reward with correct table via evaluate path: use SCALAR with care
        cis[name] = bootstrap_metrics(test.labels, pred, n_boot=2000, seed=0)

    po_rows = [
        evaluate_predictions(test.labels, po_stack[s], reward_table=DIAGNOSIS_REWARD_TABLE)
        for s in range(po_stack.shape[0])
    ]
    ur_rows = [
        evaluate_predictions(test.labels, ur_stack[s], reward_table=DIAGNOSIS_REWARD_TABLE_WITH_REFER)
        for s in range(ur_stack.shape[0])
    ]

    summary = {
        "entropy_tau_tune": {"tau": tune["tau"], "val_mean_reward": tune["val_mean_reward"]},
        "deterministic": {"point": point, "bootstrap_cis": cis},
        "probs_only_dqn_per_seed": {"seeds": po_rows, "summary": summarize_metrics(po_rows)},
        "unc_refer_dqn_per_seed": {"seeds": ur_rows, "summary": summarize_metrics(ur_rows)},
        "note": "Primary RL = per-seed mean±SD on OOF ISIC ensemble features. Refer reward = -1.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: point[k] for k in point}, indent=2))
    print("probs_only", summary["probs_only_dqn_per_seed"]["summary"])
    print("unc_refer", summary["unc_refer_dqn_per_seed"]["summary"])
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
