"""Classification metrics for diagnosis agents."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import metrics as skm

from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE, diagnosis_reward


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    report = skm.classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = skm.confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    sens = {}
    for i, name in enumerate(CLASS_NAMES):
        sens[name] = float(report[name]["recall"])
    mean_reward = float(
        np.mean([diagnosis_reward(int(t), int(p)) for t, p in zip(y_true, y_pred)])
    )
    return {
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": sens,
        "mel_sensitivity": sens["mel"],
        "bcc_sensitivity": sens["bcc"],
        "mean_reward": mean_reward,
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }


def evaluate_classifier(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Argmax over CNN softmax columns (supervised baseline)."""
    pred = np.argmax(probs, axis=1)
    return evaluate_predictions(labels, pred)


def summarize_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean ± std over seed runs for key scalars."""
    keys = ["accuracy", "balanced_accuracy", "mel_sensitivity", "bcc_sensitivity", "mean_reward"]
    out: dict[str, Any] = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0), "values": vals.tolist()}
    return out
