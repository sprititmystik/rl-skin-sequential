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

# Skin_RL diagnosis demo 8th column `unkn` (default UNKN_reward = -1).
# Alternatives in upstream: 0.0 or 0.5 (commented). We use -1 for Phase 3b.
DIAGNOSIS_REWARD_TABLE_WITH_REFER = np.concatenate(
    [DIAGNOSIS_REWARD_TABLE, np.full((7, 1), -1.0, dtype=np.float32)],
    axis=1,
)


def diagnosis_reward(gt: int, action: int, table: np.ndarray = DIAGNOSIS_REWARD_TABLE) -> float:
    return float(table[int(gt), int(action)])
