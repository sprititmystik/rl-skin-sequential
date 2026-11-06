"""Double DQN with action masking (selection + Bellman max over valid next actions)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.dqn import QNetwork
from src.envs.sequential_diagnosis import (
    ACT_REFER,
    ACT_REQUEST_META,
    ACT_REQUEST_UNC,
    N_ACTIONS,
    N_DIAG,
)


def masks_from_obs_batch(obs: torch.Tensor, d_meta: int, max_steps: int) -> torch.Tensor:
    """Build (B, n_actions) bool mask from observation batch (True = legal)."""
    b = obs.shape[0]
    meta_flag = obs[:, 7 + d_meta] > 0.5
    unc_flag = obs[:, 7 + d_meta + 3] > 0.5
    step_i = obs[:, -1] * float(max_steps)  # stored as step/max_steps
    # allow small float noise
    last_step = step_i >= (max_steps - 1 - 1e-5)
    mask = torch.ones(b, N_ACTIONS, dtype=torch.bool, device=obs.device)
    mask[:, ACT_REQUEST_META] = ~meta_flag
    mask[:, ACT_REQUEST_UNC] = ~unc_flag
    mask[last_step, ACT_REQUEST_META] = False
    mask[last_step, ACT_REQUEST_UNC] = False
    return mask


@dataclass
class SeqTransition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class SeqReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buffer: deque[SeqTransition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append(
            SeqTransition(
                state=np.asarray(state, dtype=np.float32),
                action=int(action),
                reward=float(reward),
                next_state=np.asarray(next_state, dtype=np.float32),
                done=bool(done),
            )
        )


def sample_batch(buffer: SeqReplayBuffer, batch_size: int, device: torch.device):
    idx = np.random.choice(len(buffer), size=batch_size, replace=False)
    batch = [buffer.buffer[i] for i in idx]
    states = torch.tensor(np.stack([t.state for t in batch]), dtype=torch.float32, device=device)
    actions = torch.tensor([t.action for t in batch], dtype=torch.int64, device=device)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device)
    next_states = torch.tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=device)
    dones = torch.tensor([float(t.done) for t in batch], dtype=torch.float32, device=device)
    return states, actions, rewards, next_states, dones


@torch.no_grad()
def select_action_masked(
    q_net: QNetwork,
    state: np.ndarray,
    epsilon: float,
    legal_mask: np.ndarray,
    device: torch.device,
) -> int:
    legal = np.flatnonzero(legal_mask)
    if len(legal) == 0:
        return int(ACT_REFER)
    if np.random.rand() < epsilon:
        return int(np.random.choice(legal))
    s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    q = q_net(s)[0].cpu().numpy()
    q_masked = np.full_like(q, -1e9)
    q_masked[legal] = q[legal]
    return int(np.argmax(q_masked))


def train_double_dqn_step(
    q_net: QNetwork,
    target_net: QNetwork,
    optimizer: torch.optim.Optimizer,
    buffer: SeqReplayBuffer,
    batch_size: int,
    gamma: float,
    device: torch.device,
    d_meta: int,
    max_steps: int,
    residual_lambda: float = 0.0,
) -> float:
    """Double DQN: a* = argmax_{valid} Q_online(s'); y = r + γ Q_target(s', a*) (1−d).

    If residual_lambda>0 and q_net has forward_g, add λ‖g_diag‖² on diagnose heads.
    """
    states, actions, rewards, next_states, dones = sample_batch(buffer, batch_size, device)
    next_mask = masks_from_obs_batch(next_states, d_meta, max_steps)

    with torch.no_grad():
        q_online_next = q_net(next_states)
        q_online_next = q_online_next.masked_fill(~next_mask, -1e9)
        best_next = q_online_next.argmax(dim=1)
        q_target_next = target_net(next_states).gather(1, best_next.unsqueeze(1)).squeeze(1)
        targets = rewards + gamma * q_target_next * (1.0 - dones)

    q_taken = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    loss = F.mse_loss(q_taken, targets)
    if residual_lambda > 0 and hasattr(q_net, "forward_g"):
        g = q_net.forward_g(states)
        n_diag = int(getattr(q_net, "n_diag", 7))
        loss = loss + float(residual_lambda) * (g[:, :n_diag] ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())
