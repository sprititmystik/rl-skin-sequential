"""Sequential diagnosis env: diagnose / request metadata / request uncertainty / refer.

One lesion per episode, max 3 steps, γ=1 within episode (undiscounted terminal table reward
minus per-request information cost).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.rewards import DIAGNOSIS_REWARD_TABLE, REFER_ACTION, diagnosis_reward, reward_table_with_refer

# Actions: 0..6 diagnose, 7 request_metadata, 8 request_uncertainty, 9 refer
N_DIAG = 7
ACT_REQUEST_META = 7
ACT_REQUEST_UNC = 8
ACT_REFER = 9
N_ACTIONS = 10


class SequentialDiagnosisEnv(gym.Env):
    """Sequential diagnosis with two state encodings.

    raw_meta (Phase 4b): probs(7) + meta_slots(d_meta) + meta_flag + unc(2) + unc_flag + step.
    fused (Phase 4d): current_belief(7) [=p_a before meta request, p_b after] + meta_flag
        + unc(2) + unc_flag + step. No raw metadata one-hots — same info as the gated rule.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        metadata_features: np.ndarray,
        entropy: np.ndarray,
        mutual_info: np.ndarray,
        info_cost: float = 0.1,
        max_steps: int = 3,
        refer_reward: float = -1.0,
        reward_table: np.ndarray | None = None,
        seed: int | None = 0,
        state_mode: str = "raw_meta",
        probs_b: np.ndarray | None = None,
    ):
        super().__init__()
        self.state_mode = str(state_mode)
        if self.state_mode not in ("raw_meta", "fused"):
            raise ValueError(f"Unknown state_mode={state_mode}")
        self.probs = np.asarray(probs, dtype=np.float32)  # p_a / CNN probs
        self.labels = np.asarray(labels, dtype=np.int64)
        self.entropy = np.asarray(entropy, dtype=np.float32).reshape(-1)
        self.mutual_info = np.asarray(mutual_info, dtype=np.float32).reshape(-1)
        self.n = len(self.labels)
        assert len(self.probs) == self.n == len(self.entropy) == len(self.mutual_info)

        if self.state_mode == "fused":
            if probs_b is None:
                raise ValueError("fused state_mode requires probs_b")
            self.probs_b = np.asarray(probs_b, dtype=np.float32)
            assert self.probs_b.shape == self.probs.shape
            # no raw meta slots
            self.meta_full = np.zeros((self.n, 0), dtype=np.float32)
            self.d_meta = 0
        else:
            self.probs_b = None
            self.meta_full = np.asarray(metadata_features, dtype=np.float32)
            assert len(self.meta_full) == self.n
            self.d_meta = int(self.meta_full.shape[1])

        self.info_cost = float(info_cost)
        self.max_steps = int(max_steps)
        self.refer_reward = float(refer_reward)
        self.reward_table = DIAGNOSIS_REWARD_TABLE if reward_table is None else reward_table
        self._reward_table_refer = reward_table_with_refer(self.refer_reward)

        # obs dim: 7 + d_meta + meta_flag + unc(2) + unc_flag + step
        self.obs_dim = 7 + self.d_meta + 1 + 2 + 1 + 1
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self._rng = np.random.default_rng(seed)
        self._idx = 0
        self._step_i = 0
        self._meta_revealed = False
        self._unc_revealed = False
        self._terminated = False
        # Optional per-episode belief overrides (Phase 4f domain randomisation)
        self._pa_override: np.ndarray | None = None
        self._pb_override: np.ndarray | None = None

    def set_belief_overrides(self, pa: np.ndarray | None, pb: np.ndarray | None) -> None:
        self._pa_override = None if pa is None else np.asarray(pa, dtype=np.float32).reshape(7)
        self._pb_override = None if pb is None else np.asarray(pb, dtype=np.float32).reshape(7)

    def _current_pa(self) -> np.ndarray:
        return self.probs[self._idx] if self._pa_override is None else self._pa_override

    def _current_pb(self) -> np.ndarray:
        assert self.probs_b is not None
        return self.probs_b[self._idx] if self._pb_override is None else self._pb_override

    def _obs(self) -> np.ndarray:
        o = np.zeros(self.obs_dim, dtype=np.float32)
        if self.state_mode == "fused":
            o[:7] = self._current_pb() if self._meta_revealed else self._current_pa()
            o[7] = 1.0 if self._meta_revealed else 0.0
            u0 = 8
        else:
            o[:7] = self.probs[self._idx]
            base = 7
            if self._meta_revealed:
                o[base : base + self.d_meta] = self.meta_full[self._idx]
                o[base + self.d_meta] = 1.0
            u0 = base + self.d_meta + 1
        if self._unc_revealed:
            o[u0] = self.entropy[self._idx]
            o[u0 + 1] = self.mutual_info[self._idx]
            o[u0 + 2] = 1.0
        o[-1] = float(self._step_i) / float(self.max_steps)
        return o

    def action_masks(self) -> np.ndarray:
        """True = legal. Repeat requests masked; after max_steps−1 only terminal actions."""
        m = np.ones(N_ACTIONS, dtype=bool)
        if self._meta_revealed:
            m[ACT_REQUEST_META] = False
        if self._unc_revealed:
            m[ACT_REQUEST_UNC] = False
        if self._step_i >= self.max_steps - 1:
            # must terminate this step
            m[ACT_REQUEST_META] = False
            m[ACT_REQUEST_UNC] = False
        return m

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options and "index" in options:
            self._idx = int(options["index"])
        else:
            self._idx = int(self._rng.integers(0, self.n))
        self._step_i = 0
        self._meta_revealed = False
        self._unc_revealed = False
        self._terminated = False
        self._pa_override = None
        self._pb_override = None
        if options and "pa_override" in options:
            self.set_belief_overrides(options.get("pa_override"), options.get("pb_override"))
        return self._obs(), {"index": self._idx, "label": int(self.labels[self._idx])}

    def step(self, action: int):
        if self._terminated:
            raise RuntimeError("Episode already terminated; call reset()")
        action = int(action)
        mask = self.action_masks()
        if not mask[action]:
            # illegal → no-op with small penalty, stay non-terminal (tests expect mask)
            self._step_i += 1
            if self._step_i >= self.max_steps:
                # force refer if somehow stuck
                r = self.refer_reward
                self._terminated = True
                return self._obs(), float(r), True, False, {"illegal": True, "forced_refer": True}
            return self._obs(), -0.01, False, False, {"illegal": True}

        info: dict[str, Any] = {"action": action}
        reward = 0.0
        terminated = False

        if action < N_DIAG:
            reward = float(diagnosis_reward(int(self.labels[self._idx]), action, self.reward_table))
            terminated = True
            info["terminal"] = "diagnose"
        elif action == ACT_REFER:
            reward = float(self.refer_reward)
            terminated = True
            info["terminal"] = "refer"
        elif action == ACT_REQUEST_META:
            self._meta_revealed = True
            reward = -self.info_cost
            info["reveal"] = "metadata"
        elif action == ACT_REQUEST_UNC:
            self._unc_revealed = True
            reward = -self.info_cost
            info["reveal"] = "uncertainty"
        else:
            raise ValueError(action)

        self._step_i += 1
        if not terminated and self._step_i >= self.max_steps:
            # should not happen if masks work; force refer
            reward += float(self.refer_reward)
            terminated = True
            info["forced_refer"] = True

        self._terminated = terminated
        return self._obs(), float(reward), terminated, False, info
