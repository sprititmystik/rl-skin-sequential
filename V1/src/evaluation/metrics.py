"""Classification and clinical metrics for diagnosis agents."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn import metrics as skm

from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE, diagnosis_reward

# akiec=0, bcc=1, mel=4 are malignant / needs treatment in the 7-class setup
MALIGNANT_IDX = np.array([0, 1, 4], dtype=np.int64)
BENIGN_IDX = np.array([2, 3, 5, 6], dtype=np.int64)  # bkl, df, nv, vasc


def is_malignant(y: np.ndarray) -> np.ndarray:
    return np.isin(np.asarray(y, dtype=np.int64), MALIGNANT_IDX)


def is_benign(y: np.ndarray) -> np.ndarray:
    return np.isin(np.asarray(y, dtype=np.int64), BENIGN_IDX)


def is_refer(y: np.ndarray) -> np.ndarray:
    from src.rewards import REFER_ACTION

    return np.asarray(y, dtype=np.int64) == REFER_ACTION


def malignant_mismanagement_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of true malignant lesions predicted as a **benign class**.

    Malignant↔malignant OK. Refer does **not** count as mismanagement.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    mask = is_malignant(y_true)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(is_benign(y_pred[mask])))


def benign_false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of true benign lesions predicted as malignant (refer ≠ alarm)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    mask = ~is_malignant(y_true)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(is_malignant(y_pred[mask])))


def mean_table_reward(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    table: np.ndarray | None = None,
) -> float:
    from src.rewards import DIAGNOSIS_REWARD_TABLE_WITH_REFER, REFER_ACTION

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if table is None:
        table = (
            DIAGNOSIS_REWARD_TABLE_WITH_REFER
            if int(y_pred.max(initial=0)) >= REFER_ACTION
            else DIAGNOSIS_REWARD_TABLE
        )
    return float(np.mean(table[y_true, y_pred]))


def _class_preds_for_sklearn(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Map refer → a wrong class so sklearn 7-way metrics stay defined."""
    from src.rewards import REFER_ACTION

    out = np.asarray(y_pred, dtype=np.int64).copy()
    ref = out == REFER_ACTION
    if ref.any():
        out[ref] = (np.asarray(y_true, dtype=np.int64)[ref] + 1) % len(CLASS_NAMES)
    return out


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    reward_table: np.ndarray | None = None,
) -> dict[str, Any]:
    from src.rewards import DIAGNOSIS_REWARD_TABLE_WITH_REFER, REFER_ACTION

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    table = reward_table
    if table is None:
        table = (
            DIAGNOSIS_REWARD_TABLE_WITH_REFER
            if int(y_pred.max(initial=0)) >= REFER_ACTION
            else DIAGNOSIS_REWARD_TABLE
        )
    y_cls = _class_preds_for_sklearn(y_true, y_pred)
    report = skm.classification_report(
        y_true, y_cls, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = skm.confusion_matrix(y_true, y_cls, labels=list(range(len(CLASS_NAMES))))
    sens = {name: float(report[name]["recall"]) for name in CLASS_NAMES}
    refer_rate = float(np.mean(y_pred == REFER_ACTION))
    return {
        "accuracy": float(skm.accuracy_score(y_true, y_cls)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y_true, y_cls)),
        "sensitivity": sens,
        "mel_sensitivity": sens["mel"],
        "bcc_sensitivity": sens["bcc"],
        "mean_reward": mean_table_reward(y_true, y_pred, table=table),
        "malignant_mismanagement": malignant_mismanagement_rate(y_true, y_pred),
        "benign_false_alarm": benign_false_alarm_rate(y_true, y_pred),
        "refer_rate": refer_rate,
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }


def evaluate_classifier(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Argmax over CNN softmax columns (supervised baseline)."""
    return evaluate_predictions(labels, np.argmax(probs, axis=1))


def summarize_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "accuracy",
        "balanced_accuracy",
        "mel_sensitivity",
        "bcc_sensitivity",
        "mean_reward",
        "malignant_mismanagement",
        "benign_false_alarm",
        "refer_rate",
    ]
    out: dict[str, Any] = {}
    for k in keys:
        if k not in runs[0] or any(k not in r for r in runs):
            continue
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
            "values": vals.tolist(),
        }
    return out


MetricFn = Callable[[np.ndarray, np.ndarray], float]

SCALAR_METRICS: dict[str, MetricFn] = {
    "balanced_accuracy": lambda yt, yp: float(skm.balanced_accuracy_score(yt, yp)),
    "mel_sensitivity": lambda yt, yp: _class_recall(yt, yp, CLASS_NAMES.index("mel")),
    "bcc_sensitivity": lambda yt, yp: _class_recall(yt, yp, CLASS_NAMES.index("bcc")),
    "mean_reward": mean_table_reward,
    "malignant_mismanagement": malignant_mismanagement_rate,
    "benign_false_alarm": benign_false_alarm_rate,
}


def _class_recall(y_true: np.ndarray, y_pred: np.ndarray, class_idx: int) -> float:
    mask = np.asarray(y_true) == class_idx
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.asarray(y_pred)[mask] == class_idx))


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: MetricFn,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap CI by resampling lesions with replacement."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    point = float(metric_fn(y_true, y_pred))
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = metric_fn(y_true[idx], y_pred[idx])
    finite = stats[np.isfinite(stats)]
    if len(finite) == 0:
        lo = hi = float("nan")
    else:
        lo = float(np.quantile(finite, alpha / 2))
        hi = float(np.quantile(finite, 1 - alpha / 2))
    return {
        "estimate": point,
        "ci_low": lo,
        "ci_high": hi,
        "n_boot": n_boot,
        "n_boot_finite": int(len(finite)),
        "seed": seed,
    }


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    metrics: dict[str, MetricFn] | None = None,
) -> dict[str, dict[str, float]]:
    metrics = metrics or SCALAR_METRICS
    return {
        name: bootstrap_ci(y_true, y_pred, fn, n_boot=n_boot, seed=seed)
        for name, fn in metrics.items()
    }


def paired_bootstrap_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    metric_fn: MetricFn,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap on (metric_a - metric_b) over the same resampled lesions.

    Returns difference estimate (a−b), percentile CI, and two-sided p-value
    (fraction of bootstrap diffs with opposite sign to the point estimate, ×2, capped at 1).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred_a = np.asarray(y_pred_a, dtype=np.int64)
    y_pred_b = np.asarray(y_pred_b, dtype=np.int64)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    point = float(metric_fn(y_true, y_pred_a) - metric_fn(y_true, y_pred_b))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = metric_fn(y_true[idx], y_pred_a[idx]) - metric_fn(y_true[idx], y_pred_b[idx])
    lo = float(np.quantile(diffs, alpha / 2))
    hi = float(np.quantile(diffs, 1 - alpha / 2))
    # two-sided p: how often bootstrap diff crosses or equals 0 away from the estimate
    if point == 0:
        p = 1.0
    else:
        p = float(np.mean(diffs * np.sign(point) <= 0) * 2.0)
        p = min(p, 1.0)
    return {
        "diff_estimate": point,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p,
        "n_boot": n_boot,
        "seed": seed,
    }


def paired_bootstrap_metrics(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    metrics: dict[str, MetricFn] | None = None,
) -> dict[str, dict[str, float]]:
    metrics = metrics or SCALAR_METRICS
    return {
        name: paired_bootstrap_test(
            y_true, y_pred_a, y_pred_b, fn, n_boot=n_boot, seed=seed
        )
        for name, fn in metrics.items()
    }
