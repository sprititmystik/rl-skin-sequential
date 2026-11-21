"""Deep Q-network matching Skin_RL / Barata diagnosis architecture."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """Dense(256)+ReLU on features, concat class probs, linear Q-heads.

    If n_classes==0 the whole state is treated as the feature vector (probs-only ablation).
    """

    def __init__(self, n_features: int = 512, n_classes: int = 7, n_actions: int = 7, dropout: float = 0.05):
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes
        self.feat_drop1 = nn.Dropout(dropout)
        self.fc = nn.Linear(n_features, 256)
        self.feat_drop2 = nn.Dropout(dropout)
        self.head = nn.Linear(256 + n_classes, n_actions)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if self.n_classes == 0:
            x = self.feat_drop1(state)
            x = F.relu(self.fc(x))
            x = self.feat_drop2(x)
            return self.head(x)
        feat = state[..., : self.n_features]
        prob = state[..., self.n_features : self.n_features + self.n_classes]
        x = self.feat_drop1(feat)
        x = F.relu(self.fc(x))
        x = self.feat_drop2(x)
        x = torch.cat([x, prob], dim=-1)
        return self.head(x)


class ResidualQNetwork(QNetwork):
    """Phase 4f: Q_diag(s,a) = Σ_c p(c) R[c,a] + g_θ(s)_a; request/refer = g only."""

    def __init__(
        self,
        n_features: int = 512,
        n_classes: int = 7,
        n_actions: int = 7,
        dropout: float = 0.05,
        reward_table: np.ndarray | None = None,
        n_diag: int = 7,
    ):
        super().__init__(n_features, n_classes, n_actions, dropout)
        self.n_diag = int(n_diag)
        if reward_table is None:
            from src.rewards import DIAGNOSIS_REWARD_TABLE

            reward_table = DIAGNOSIS_REWARD_TABLE
        r = np.asarray(reward_table, dtype=np.float32)[:n_diag, :n_diag]
        self.register_buffer("R", torch.tensor(r, dtype=torch.float32))

    def belief_probs(self, state: torch.Tensor) -> torch.Tensor:
        """Class probs: trailing n_classes if Barata features∥probs; else leading n_diag (fused/seq)."""
        if self.n_classes > 0:
            return state[..., self.n_features : self.n_features + self.n_classes]
        return state[..., : self.n_diag]

    def forward_g(self, state: torch.Tensor) -> torch.Tensor:
        return super().forward(state)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        g = self.forward_g(state)
        p = self.belief_probs(state)
        er = p @ self.R
        q = g.clone()
        q[..., : self.n_diag] = er + g[..., : self.n_diag]
        return q


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buffer: deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append(
            Transition(
                state=state.astype(np.float32),
                action=int(action),
                reward=float(reward),
                next_state=next_state.astype(np.float32),
                done=bool(done),
            )
        )


def sample_batch(buffer: ReplayBuffer, batch_size: int, device: torch.device):
    idx = np.random.choice(len(buffer), size=batch_size, replace=False)
    batch = [buffer.buffer[i] for i in idx]
    states = torch.tensor(np.stack([t.state for t in batch]), dtype=torch.float32, device=device)
    actions = torch.tensor([t.action for t in batch], dtype=torch.int64, device=device)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device)
    next_states = torch.tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=device)
    dones = torch.tensor([float(t.done) for t in batch], dtype=torch.float32, device=device)
    return states, actions, rewards, next_states, dones


@torch.no_grad()
def select_action(
    q_net: QNetwork,
    state: np.ndarray,
    epsilon: float,
    n_actions: int,
    device: torch.device,
) -> int:
    if np.random.rand() < epsilon:
        return int(np.random.randint(n_actions))
    s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    q = q_net(s)
    return int(torch.argmax(q, dim=1).item())


def train_dqn_step(
    q_net: QNetwork,
    target_net: QNetwork,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    batch_size: int,
    gamma: float,
    device: torch.device,
) -> float:
    """Phase-1 Skin_RL fidelity: terminal target forced to −1 (ignores r).

    Do **not** use for Phase 3+ one-lesion episodes — see `train_dqn_step_standard`.
    """
    states, actions, rewards, next_states, dones = sample_batch(buffer, batch_size, device)
    with torch.no_grad():
        next_q = target_net(next_states).max(dim=1).values
        # Skin_RL: updated = r + gamma * maxQ' ; then * (1-done) - done
        targets = rewards + gamma * next_q
        targets = targets * (1.0 - dones) - dones

    q_values = q_net(states)
    q_taken = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    loss = F.huber_loss(q_taken, targets)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


def train_dqn_step_standard(
    q_net: QNetwork,
    target_net: QNetwork,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    batch_size: int,
    gamma: float,
    device: torch.device,
    loss: str = "mse",
    huber_delta: float = 1.0,
    residual_lambda: float = 0.0,
) -> float:
    """Standard DQN TD target: y = r + γ maxQ'(s',a') (1−done); on terminal, y = r.

    Used by Phase 3+ trainers. Phase 1 reproduction keeps `train_dqn_step` (Skin_RL −1 quirk).

    Loss: ``mse`` (default for Phase 3+) learns E[r|s,a]; ``huber`` with small δ (e.g. 1)
    relative to reward span (−5…+5) spends most mass in the L1 regime and tracks a
    soft median instead — see tests/test_huber_vs_mse.py.

    If residual_lambda>0 and q_net has forward_g, add λ‖g‖² on diagnose heads.
    """
    states, actions, rewards, next_states, dones = sample_batch(buffer, batch_size, device)
    with torch.no_grad():
        next_q = target_net(next_states).max(dim=1).values
        targets = rewards + gamma * next_q * (1.0 - dones)

    q_values = q_net(states)
    q_taken = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    loss_name = loss.lower()
    if loss_name == "mse":
        loss_t = F.mse_loss(q_taken, targets)
    elif loss_name == "huber":
        loss_t = F.huber_loss(q_taken, targets, delta=float(huber_delta))
    else:
        raise ValueError(f"Unknown loss={loss!r}; expected 'mse' or 'huber'")

    if residual_lambda > 0 and hasattr(q_net, "forward_g"):
        g = q_net.forward_g(states)
        n_diag = int(getattr(q_net, "n_diag", 7))
        loss_t = loss_t + float(residual_lambda) * (g[:, :n_diag] ** 2).mean()

    optimizer.zero_grad()
    loss_t.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
    optimizer.step()
    return float(loss_t.item())
