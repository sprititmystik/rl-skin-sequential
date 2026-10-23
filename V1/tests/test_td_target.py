"""TD target: Phase-1 Skin_RL quirk vs standard terminal y=r."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.agents.dqn import QNetwork, ReplayBuffer, train_dqn_step, train_dqn_step_standard


def _fill_terminal(buffer: ReplayBuffer, r: float = 5.0) -> None:
    s = np.zeros(7, dtype=np.float32)
    # many identical terminal transitions with reward r
    for _ in range(120):
        buffer.push(s, 0, r, s, True)


def test_standard_terminal_target_equals_reward():
    device = torch.device("cpu")
    q = QNetwork(7, 0, 7, 0.0).to(device)
    tgt = QNetwork(7, 0, 7, 0.0).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=0.01)
    buf = ReplayBuffer(200)
    _fill_terminal(buf, r=5.0)
    # After several steps, Q(s,a) should move toward 5 (not -1)
    for _ in range(50):
        train_dqn_step_standard(q, tgt, opt, buf, batch_size=32, gamma=0.99, device=device)
    with torch.no_grad():
        qv = q(torch.zeros(1, 7)).max().item()
    assert qv > 2.0, f"expected Q near +5, got {qv}"


def test_skinrl_terminal_target_pulls_toward_minus_one():
    device = torch.device("cpu")
    q = QNetwork(7, 0, 7, 0.0).to(device)
    tgt = QNetwork(7, 0, 7, 0.0).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=0.01)
    buf = ReplayBuffer(200)
    _fill_terminal(buf, r=5.0)
    for _ in range(50):
        train_dqn_step(q, tgt, opt, buf, batch_size=32, gamma=0.99, device=device)
    with torch.no_grad():
        qv = q(torch.zeros(1, 7)).max().item()
    assert qv < 2.0, f"Skin_RL quirk should pull Q toward -1, got {qv}"
