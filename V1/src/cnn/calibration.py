"""Post-hoc calibration of OOF CNN probabilities (no CNN retraining).

Class-balanced CE ⇒ probs behave as if priors were uniform. We
(a) multiply by the RL-train class prior and renormalise, then
(b) fit a single temperature on the RL-train split (NLL) and apply everywhere.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def class_prior(labels: np.ndarray, n_classes: int = 7, eps: float = 1e-8) -> np.ndarray:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes).astype(np.float64)
    pri = counts / counts.sum()
    return np.maximum(pri, eps)


def prior_correct(probs: np.ndarray, prior: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0) * prior[None, :]
    return p / p.sum(axis=1, keepdims=True)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def temperature_apply(probs: np.ndarray, T: float, eps: float = 1e-12) -> np.ndarray:
    logp = np.log(np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0))
    return _softmax(logp / T)


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs[np.arange(len(labels)), np.asarray(labels, dtype=np.int64)], eps, 1.0)
    return float(-np.mean(np.log(p)))


def fit_temperature(probs: np.ndarray, labels: np.ndarray, bounds=(0.05, 10.0)) -> float:
    res = minimize_scalar(
        lambda T: nll(temperature_apply(probs, T), labels),
        bounds=bounds,
        method="bounded",
    )
    return float(res.x)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """Top-label expected calibration error with equal-width confidence bins."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        if n == 0:
            bins.append({"lo": lo, "hi": hi, "n": 0})
            continue
        gap = abs(acc[m].mean() - conf[m].mean())
        total += n / len(labels) * gap
        bins.append({"lo": lo, "hi": hi, "n": n, "acc": float(acc[m].mean()), "conf": float(conf[m].mean())})
    return {"ece": float(total), "n_bins": n_bins, "bins": bins}


def per_class_reliability(probs: np.ndarray, labels: np.ndarray, n_classes: int = 7) -> list[dict]:
    """Mean predicted prob vs observed frequency, per class (marginal calibration)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    out = []
    for c in range(n_classes):
        out.append(
            {
                "class": c,
                "mean_pred_prob": float(probs[:, c].mean()),
                "observed_freq": float((labels == c).mean()),
            }
        )
    return out


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)
