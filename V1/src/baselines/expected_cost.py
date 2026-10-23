"""Non-RL cost-sensitive baselines on CNN probabilities."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from src.evaluation.metrics import mean_table_reward
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE


def expected_reward_predict(
    probs: np.ndarray,
    table: np.ndarray = DIAGNOSIS_REWARD_TABLE,
) -> np.ndarray:
    """Bayes action under the reward table: a* = argmax_a Σ_c p(c) R[c,a]."""
    probs = np.asarray(probs, dtype=np.float64)
    # expected reward for each action: (N, A) = probs @ table  (table is C×A)
    exp_r = probs @ table.astype(np.float64)
    return np.argmax(exp_r, axis=1).astype(np.int64)


def expected_reward_with_refer(
    probs: np.ndarray,
    table: np.ndarray,
    refer_action: int,
    refer_reward: float,
) -> np.ndarray:
    """Diagnose with Bayes over non-refer actions; refer if max_a E[R|a] < refer_reward."""
    probs = np.asarray(probs, dtype=np.float64)
    n_diag = table.shape[1] if table.shape[1] <= refer_action else refer_action
    # Use diagnosis columns only for the max comparison
    diag_table = table[:, :n_diag]
    exp_diag = probs @ diag_table.astype(np.float64)
    best_diag = np.argmax(exp_diag, axis=1).astype(np.int64)
    best_val = exp_diag.max(axis=1)
    pred = best_diag.copy()
    pred[best_val < refer_reward] = refer_action
    return pred


def entropy_then_expected_reward(
    probs: np.ndarray,
    entropy: np.ndarray,
    tau: float,
    table: np.ndarray = DIAGNOSIS_REWARD_TABLE,
    refer_action: int = 7,
) -> np.ndarray:
    """Refer if entropy > τ; else Bayes expected-reward diagnosis (no refer)."""
    pred = expected_reward_predict(probs, table=table)
    pred = pred.copy()
    pred[np.asarray(entropy) > tau] = refer_action
    return pred



def weighted_prob_predict(probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Class-weighted argmax: a* = argmax_c w_c p_c."""
    probs = np.asarray(probs, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    return np.argmax(probs * weights, axis=1).astype(np.int64)


def tune_class_weights(
    probs_val: np.ndarray,
    labels_val: np.ndarray,
    malignant_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
    benign_grid: tuple[float, ...] = (0.5, 1.0, 2.0),
    table: np.ndarray = DIAGNOSIS_REWARD_TABLE,
) -> dict[str, Any]:
    """Exhaustive grid search of per-class weights on val; objective = mean table reward.

    Malignant classes (akiec, bcc, mel) use `malignant_grid`;
    benign classes (bkl, df, nv, vasc) use `benign_grid`.
    """
    mal_idx = [CLASS_NAMES.index(c) for c in ("akiec", "bcc", "mel")]
    ben_idx = [CLASS_NAMES.index(c) for c in ("bkl", "df", "nv", "vasc")]

    best_w = np.ones(7, dtype=np.float64)
    best_reward = -np.inf
    n_configurations = 0
    history = []

    for mal_ws in itertools.product(malignant_grid, repeat=3):
        for ben_ws in itertools.product(benign_grid, repeat=4):
            n_configurations += 1
            w = np.ones(7, dtype=np.float64)
            for i, wi in zip(mal_idx, mal_ws):
                w[i] = wi
            for i, wi in zip(ben_idx, ben_ws):
                w[i] = wi
            pred = weighted_prob_predict(probs_val, w)
            r = mean_table_reward(labels_val, pred, table=table)
            if r > best_reward:
                best_reward = r
                best_w = w.copy()
                history.append({"reward": float(r), "weights": best_w.tolist()})

    return {
        "weights": best_w.tolist(),
        "weight_by_class": {CLASS_NAMES[i]: float(best_w[i]) for i in range(7)},
        "val_mean_reward": float(best_reward),
        "n_configurations": n_configurations,
        "malignant_grid": list(malignant_grid),
        "benign_grid": list(benign_grid),
        "n_improvements_logged": len(history),
    }
