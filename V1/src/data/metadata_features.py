"""Age / sex / localisation encoding for sequential agents and VOI checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEX_LEVELS = ("female", "male")  # unknown/missing → zeros + handled by miss flag if needed
# HAM + ISIC localisation union (stable order)
LOCALISATION_LEVELS = (
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "upper extremity",
)


@dataclass
class MetadataEncoder:
    """Fit age mean/sd on train; transform to [age_z, age_miss, sex_oh..., loc_oh...]."""

    age_mean: float
    age_sd: float
    sex_levels: tuple[str, ...] = SEX_LEVELS
    loc_levels: tuple[str, ...] = LOCALISATION_LEVELS

    @property
    def n_features(self) -> int:
        return 2 + len(self.sex_levels) + len(self.loc_levels)  # age_z, age_miss, sex, loc

    @classmethod
    def fit(cls, meta: pd.DataFrame) -> "MetadataEncoder":
        age = pd.to_numeric(meta["age"], errors="coerce").to_numpy(dtype=np.float64)
        present = np.isfinite(age)
        mu = float(age[present].mean()) if present.any() else 0.0
        sd = float(age[present].std() + 1e-8) if present.any() else 1.0
        return cls(age_mean=mu, age_sd=sd)

    def transform(self, meta: pd.DataFrame) -> np.ndarray:
        n = len(meta)
        out = np.zeros((n, self.n_features), dtype=np.float32)
        age = pd.to_numeric(meta["age"], errors="coerce").to_numpy(dtype=np.float64)
        miss = ~np.isfinite(age)
        out[:, 0] = np.where(miss, 0.0, (age - self.age_mean) / self.age_sd).astype(np.float32)
        out[:, 1] = miss.astype(np.float32)
        sex = meta["sex"].astype(str).str.strip().str.lower().to_numpy()
        for i, lev in enumerate(self.sex_levels):
            out[:, 2 + i] = (sex == lev).astype(np.float32)
        loc = meta["localization"].astype(str).str.strip().str.lower().to_numpy()
        base = 2 + len(self.sex_levels)
        for i, lev in enumerate(self.loc_levels):
            out[:, base + i] = (loc == lev).astype(np.float32)
        return out


def coverage_report(meta: pd.DataFrame) -> dict:
    age = pd.to_numeric(meta["age"], errors="coerce")
    age_ok = age.notna()
    sex = meta["sex"].astype(str).str.strip().str.lower()
    sex_ok = sex.isin(["female", "male"])
    loc = meta["localization"].astype(str).str.strip().str.lower()
    loc_ok = ~loc.isin(["", "nan", "unknown", "none"]) & meta["localization"].notna()
    all3 = age_ok & sex_ok & loc_ok
    n = len(meta)
    return {
        "n": int(n),
        "age_present_pct": float(100 * age_ok.mean()),
        "sex_present_pct": float(100 * sex_ok.mean()),
        "localization_present_pct": float(100 * loc_ok.mean()),
        "all_three_present_pct": float(100 * all3.mean()),
        "age_missing": int((~age_ok).sum()),
        "sex_missing": int((~sex_ok).sum()),
        "localization_missing": int((~loc_ok).sum()),
    }
