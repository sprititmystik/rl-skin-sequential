"""One-step diagnosis MDP used by Barata / Skin_RL demos.

Each env step is one lesion: observe CNN state, pick a diagnosis, get table reward,
then advance to the next lesion. An episode is a chain of n_patients lesions.
"""

from __future__ import annotations

import numpy as np

from src.rewards import DIAGNOSIS_REWARD_TABLE, diagnosis_reward


class ClassBalancedSampler:
    """Sample indices with P(class) = empirical prior (Skin_RL training sampler)."""

    def __init__(self, labels: np.ndarray, rng: np.random.Generator):
        self.labels = labels.astype(np.int64)
        self.rng = rng
        self.by_class: dict[int, np.ndarray] = {}
        for c in np.unique(labels):
            self.by_class[int(c)] = np.where(labels == c)[0]
        counts = np.bincount(labels, minlength=7).astype(np.float64)
        self.weights = counts / counts.sum()
        self.classes = np.arange(len(self.weights))

    def sample_index(self) -> int:
        c = int(self.rng.choice(self.classes, p=self.weights))
        return int(self.rng.choice(self.by_class[c]))


class OneStepDiagnosisEnv:
    def __init__(
        self,
        states: np.ndarray,
        labels: np.ndarray,
        n_patients: int = 100,
        reward_table: np.ndarray = DIAGNOSIS_REWARD_TABLE,
        balanced: bool = True,
        seed: int = 0,
    ):
        self.states = states.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.n_patients = int(n_patients)
        self.reward_table = reward_table
        self.balanced = balanced
        self.rng = np.random.default_rng(seed)
        self.sampler = ClassBalancedSampler(self.labels, self.rng) if balanced else None
        self._seq = 0
        self.patients_seen = 0
        self.state: np.ndarray | None = None
        self.gt: int | None = None

    def _next_index(self) -> int:
        if self.balanced and self.sampler is not None:
            return self.sampler.sample_index()
        idx = self._seq % len(self.labels)
        self._seq += 1
        return idx

    def reset(self) -> np.ndarray:
        self.patients_seen = 0
        if not self.balanced:
            self._seq = 0
        idx = self._next_index()
        self.state = self.states[idx]
        self.gt = int(self.labels[idx])
        return self.state.copy()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        assert self.state is not None and self.gt is not None
        reward = diagnosis_reward(self.gt, action, self.reward_table)
        info = {"gt": self.gt, "action": int(action)}
        self.patients_seen += 1
        done = self.patients_seen >= self.n_patients
        next_idx = self._next_index()
        next_state = self.states[next_idx]
        self.state = next_state
        self.gt = int(self.labels[next_idx])
        return next_state.copy(), float(reward), bool(done), info
