"""Expert reward tables from Barata / Skin_RL (diagnosis setting)."""

from __future__ import annotations

import numpy as np

# Class order matches sklearn LabelEncoder on HAM labels and params.json CLASSES:
# akiec, bcc, bkl, df, mel, nv, vasc
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
REFER_ACTION = 7
ACTION_NAMES = CLASS_NAMES + ["refer"]

# Rows = ground truth, columns = predicted action. From Skin_RL diagnosis demo
# (unknown column dropped). Same numbers as Fig. 1a after reordering classes.
DIAGNOSIS_REWARD_TABLE = np.array(
    [
        [2, -2, -3, -3, -2, -3, -3],  # akiec
        [-2, 3, -4, -4, -2, -4, -4],  # bcc
        [-2, -2, 1, -2, -3, -2, -2],  # bkl
        [-2, -2, -2, 1, -3, -2, -2],  # df
        [-4, -3, -5, -5, 5, -5, -5],  # mel
        [-2, -2, -2, -2, -3, 1, -2],  # nv
        [-2, -2, -2, -2, -3, -2, 1],  # vasc
    ],
    dtype=np.float32,
)

# Phase 6 Idea E: softer-MEL sensitivity table derived from Fig. 1a by halving
# off-diagonal magnitudes on the MEL row/column (diagonals unchanged). Paper Methods:
# "modifications to the reward table resulted in only minor changes or degradation".
DIAGNOSIS_REWARD_TABLE_SOFT_MEL = np.array(
    [
        [2, -2, -3, -3, -1, -3, -3],  # akiec (MEL col -2→-1)
        [-2, 3, -4, -4, -1, -4, -4],  # bcc
        [-2, -2, 1, -2, -1.5, -2, -2],  # bkl
        [-2, -2, -2, 1, -1.5, -2, -2],  # df
        [-2, -1.5, -2.5, -2.5, 5, -2.5, -2.5],  # mel (off-diag halved)
        [-2, -2, -2, -2, -1.5, 1, -2],  # nv
        [-2, -2, -2, -2, -1.5, -2, 1],  # vasc
    ],
    dtype=np.float32,
)


def reward_table_with_refer(refer_reward: float = -1.0) -> np.ndarray:
    """7×8 table: diagnosis cols as Skin_RL; refer col = constant `refer_reward`."""
    col = np.full((7, 1), float(refer_reward), dtype=np.float32)
    return np.concatenate([DIAGNOSIS_REWARD_TABLE, col], axis=1)


# Primary Phase 3 setting (upstream UNKN_reward = -1)
DIAGNOSIS_REWARD_TABLE_WITH_REFER = reward_table_with_refer(-1.0)


def diagnosis_reward(gt: int, action: int, table: np.ndarray = DIAGNOSIS_REWARD_TABLE) -> float:
    return float(table[int(gt), int(action)])
