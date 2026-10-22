"""Predictive entropy and mutual information from MC softmax samples."""

from __future__ import annotations

import numpy as np


def _entropy(p: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    return -np.sum(p * np.log(p), axis=axis)


def predictive_entropy_and_mi(mc_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mc_probs: (T, N, C) → mean_probs (N,C), predictive_entropy (N,), MI (N,).

    predictive entropy = H[E_t p_t]
    mutual information  = H[E_t p_t] - E_t[H[p_t]]  (epistemic)
    """
    mean_probs = mc_probs.mean(axis=0)
    pred_ent = _entropy(mean_probs, axis=-1)
    sample_ent = _entropy(mc_probs, axis=-1).mean(axis=0)
    mi = pred_ent - sample_ent
    return mean_probs.astype(np.float32), pred_ent.astype(np.float32), mi.astype(np.float32)
