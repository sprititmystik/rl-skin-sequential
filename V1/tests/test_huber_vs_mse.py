"""Huber δ=1 tracks a soft median; MSE tracks E[r] when rewards span ≫ δ."""

from __future__ import annotations

import numpy as np
import torch

from src.agents.dqn import QNetwork, ReplayBuffer, train_dqn_step_standard


def _train_two_point(loss: str, n_samples: int = 8000, seed: int = 0) -> float:
    """Fixed state, action 0: r=+5 w.p. 0.4, r=−3 w.p. 0.6. Return Q(s,0).

    Uses a one-hot state so the Dense+ReLU path has a non-zero activation (all-zero
    state + zero-init collapses to a single bias and converges slowly).
    """
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")
    q = QNetwork(7, 0, 7, 0.0).to(device)
    tgt = QNetwork(7, 0, 7, 0.0).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=1e-2)
    buf = ReplayBuffer(n_samples)
    s = np.zeros(7, dtype=np.float32)
    s[0] = 1.0
    for _ in range(n_samples):
        r = 5.0 if rng.random() < 0.4 else -3.0
        buf.push(s, 0, r, s, True)
    for _ in range(5000):
        train_dqn_step_standard(
            q, tgt, opt, buf, batch_size=128, gamma=0.0, device=device, loss=loss, huber_delta=1.0
        )
        tgt.load_state_dict(q.state_dict())
    with torch.no_grad():
        return float(q(torch.tensor(s, device=device).unsqueeze(0))[0, 0].item())


def test_mse_learns_mean_reward():
    # E[r] = 0.4*5 + 0.6*(-3) = 0.2
    q = _train_two_point("mse")
    assert abs(q - 0.2) < 0.1, f"MSE Q should be near mean 0.2, got {q}"


def test_huber_delta1_tracks_soft_median_not_mean():
    # With δ=1 ≪ |rewards|, Huber ≈ L1 → soft median of {−3,+5} with P(−3)=0.6 → near −3
    q = _train_two_point("huber")
    assert q < -1.0, f"Huber δ=1 Q should be ≪ mean (≈−2.3), got {q}"
