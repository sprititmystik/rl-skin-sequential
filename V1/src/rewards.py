"""Expert reward tables from Barata / Skin_RL (diagnosis setting)."""

from __future__ import annotations

import numpy as np

# Class order matches sklearn LabelEncoder on HAM labels and params.json CLASSES:
# akiec, bcc, bkl, df, mel, nv, vasc
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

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


def diagnosis_reward(gt: int, action: int, table: np.ndarray = DIAGNOSIS_REWARD_TABLE) -> float:
    return float(table[int(gt), int(action)])
