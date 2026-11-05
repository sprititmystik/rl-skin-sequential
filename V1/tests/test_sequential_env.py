"""SequentialDiagnosisEnv: masking, costs, termination, reveal logic."""

from __future__ import annotations

import numpy as np

from src.envs.sequential_diagnosis import (
    ACT_REFER,
    ACT_REQUEST_META,
    ACT_REQUEST_UNC,
    N_DIAG,
    SequentialDiagnosisEnv,
)


def _tiny_env(info_cost=0.1, max_steps=3):
    probs = np.array([[0.05, 0.05, 0.05, 0.05, 0.1, 0.65, 0.05]], dtype=np.float32)
    labels = np.array([5], dtype=np.int64)
    meta = np.array([[1.0, 0.0, 1.0, 0.0] + [0.0] * 14], dtype=np.float32)  # will pad
    # match default encoder width: 2 + 2 + 14 = 18
    meta = np.zeros((1, 18), dtype=np.float32)
    meta[0, 0] = 0.5
    meta[0, 2] = 1.0  # female
    ent = np.array([0.3], dtype=np.float32)
    mi = np.array([0.01], dtype=np.float32)
    return SequentialDiagnosisEnv(probs, labels, meta, ent, mi, info_cost=info_cost, max_steps=max_steps, seed=0)


def test_reset_obs_flags_zero():
    env = _tiny_env()
    obs, info = env.reset(options={"index": 0})
    assert info["label"] == 5
    assert obs.shape == (env.obs_dim,)
    assert obs[7 + env.d_meta] == 0.0  # meta flag
    u0 = 7 + env.d_meta + 1
    assert obs[u0 + 2] == 0.0  # unc flag
    assert np.allclose(obs[:7], env.probs[0])


def test_request_metadata_costs_and_reveals():
    env = _tiny_env(info_cost=0.25)
    env.reset(options={"index": 0})
    obs, r, term, _, info = env.step(ACT_REQUEST_META)
    assert not term
    assert r == -0.25
    assert info["reveal"] == "metadata"
    assert obs[7 + env.d_meta] == 1.0
    assert abs(obs[7] - 0.5) < 1e-5  # age_z revealed


def test_repeat_request_masked():
    env = _tiny_env()
    env.reset(options={"index": 0})
    env.step(ACT_REQUEST_META)
    mask = env.action_masks()
    assert mask[ACT_REQUEST_META] == False
    assert mask[ACT_REQUEST_UNC] == True


def test_diagnose_terminates_with_table_reward():
    env = _tiny_env()
    env.reset(options={"index": 0})
    # correct nv = +1
    obs, r, term, _, info = env.step(5)
    assert term
    assert info["terminal"] == "diagnose"
    assert r == 1.0


def test_refer_terminates():
    env = _tiny_env()
    env.reset(options={"index": 0})
    _, r, term, _, info = env.step(ACT_REFER)
    assert term and info["terminal"] == "refer" and r == -1.0


def test_last_step_masks_requests():
    env = _tiny_env(max_steps=3)
    env.reset(options={"index": 0})
    env.step(ACT_REQUEST_META)
    env.step(ACT_REQUEST_UNC)
    # step_i == 2, max_steps-1 == 2 → requests masked
    mask = env.action_masks()
    assert mask[ACT_REQUEST_META] == False
    assert mask[ACT_REQUEST_UNC] == False
    assert bool(mask[0]) and bool(mask[ACT_REFER])


def test_uncertainty_reveal():
    env = _tiny_env()
    env.reset(options={"index": 0})
    obs, r, term, _, info = env.step(ACT_REQUEST_UNC)
    assert not term and r == -0.1 and info["reveal"] == "uncertainty"
    u0 = 7 + env.d_meta + 1
    assert obs[u0 + 2] == 1.0
    assert abs(obs[u0] - 0.3) < 1e-5


def _fused_env(info_cost=0.1):
    pa = np.array([[0.1, 0.1, 0.1, 0.1, 0.1, 0.4, 0.1]], dtype=np.float32)
    pb = np.array([[0.05, 0.05, 0.05, 0.05, 0.05, 0.7, 0.05]], dtype=np.float32)
    labels = np.array([5], dtype=np.int64)
    meta = np.zeros((1, 0), dtype=np.float32)
    ent = np.array([0.3], dtype=np.float32)
    mi = np.array([0.01], dtype=np.float32)
    return SequentialDiagnosisEnv(
        pa, labels, meta, ent, mi, info_cost=info_cost, max_steps=3, seed=0, state_mode="fused", probs_b=pb
    )


def test_fused_obs_starts_as_pa():
    env = _fused_env()
    obs, _ = env.reset(options={"index": 0})
    assert env.obs_dim == 12
    assert env.d_meta == 0
    assert np.allclose(obs[:7], env.probs[0])
    assert obs[7] == 0.0  # meta flag


def test_fused_meta_request_swaps_to_pb():
    env = _fused_env(info_cost=0.2)
    env.reset(options={"index": 0})
    obs, r, term, _, info = env.step(ACT_REQUEST_META)
    assert not term and r == -0.2 and info["reveal"] == "metadata"
    assert obs[7] == 1.0
    assert np.allclose(obs[:7], env.probs_b[0])
    assert env.action_masks()[ACT_REQUEST_META] == False
