"""Hand-checked unit tests for clinical metrics and bootstrap helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    BENIGN_IDX,
    MALIGNANT_IDX,
    benign_false_alarm_rate,
    bootstrap_ci,
    malignant_mismanagement_rate,
    mean_table_reward,
    paired_bootstrap_test,
)
from src.rewards import DIAGNOSIS_REWARD_TABLE, CLASS_NAMES


def test_class_index_groups():
    assert set(CLASS_NAMES[i] for i in MALIGNANT_IDX) == {"akiec", "bcc", "mel"}
    assert set(CLASS_NAMES[i] for i in BENIGN_IDX) == {"bkl", "df", "nv", "vasc"}


def test_malignant_mismanagement_hand():
    # mel=4, bcc=1, nv=5, bkl=2
    # true: mel, mel, bcc, nv
    # pred: nv, bcc, mel, mel
    # malignant cases: 0,1,2 → preds nv(benign mismanage), bcc(ok), mel(ok)
    # rate = 1/3
    y_true = np.array([4, 4, 1, 5])
    y_pred = np.array([5, 1, 4, 4])
    assert malignant_mismanagement_rate(y_true, y_pred) == pytest.approx(1 / 3)


def test_refer_not_malignant_mismanagement():
    from src.rewards import REFER_ACTION

    # true mel, pred refer → not a benign call
    y_true = np.array([4, 4, 1])
    y_pred = np.array([REFER_ACTION, 5, 1])  # refer, nv(mismanage), bcc(ok)
    assert malignant_mismanagement_rate(y_true, y_pred) == pytest.approx(1 / 3)


def test_benign_false_alarm_hand():
    # true: nv, nv, bkl, mel
    # pred: mel, nv, bcc, nv
    # benign cases: 0,1,2 → mel(alarm), nv(ok), bcc(alarm) → 2/3
    y_true = np.array([5, 5, 2, 4])
    y_pred = np.array([4, 5, 1, 5])
    assert benign_false_alarm_rate(y_true, y_pred) == pytest.approx(2 / 3)


def test_mean_table_reward_hand():
    # gt mel(4) pred mel(4) → +5; gt nv(5) pred nv(5) → +1; mean = 3
    y_true = np.array([4, 5])
    y_pred = np.array([4, 5])
    assert mean_table_reward(y_true, y_pred) == pytest.approx(3.0)
    assert DIAGNOSIS_REWARD_TABLE[4, 4] == 5
    assert DIAGNOSIS_REWARD_TABLE[5, 5] == 1


def test_bootstrap_ci_contains_point_and_is_deterministic():
    y_true = np.array([4, 4, 5, 5, 1, 2, 4, 1, 5, 2])
    y_pred = np.array([4, 5, 5, 4, 1, 2, 4, 1, 5, 2])
    a = bootstrap_ci(y_true, y_pred, mean_table_reward, n_boot=200, seed=0)
    b = bootstrap_ci(y_true, y_pred, mean_table_reward, n_boot=200, seed=0)
    assert a["estimate"] == b["estimate"]
    assert a["ci_low"] == b["ci_low"]
    assert a["ci_high"] == b["ci_high"]
    assert a["ci_low"] <= a["estimate"] <= a["ci_high"]


def test_paired_bootstrap_zero_when_identical():
    y = np.array([4, 5, 1, 2, 5, 4])
    pred = np.array([4, 5, 1, 2, 5, 4])
    out = paired_bootstrap_test(
        y, pred, pred, mean_table_reward, n_boot=100, seed=1
    )
    assert out["diff_estimate"] == pytest.approx(0.0)
    assert out["p_value"] == pytest.approx(1.0)
