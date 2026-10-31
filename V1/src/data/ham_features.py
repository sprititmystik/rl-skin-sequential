"""Load Skin_RL precomputed HAM features and join to metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.rewards import CLASS_NAMES

PROB_COLS = CLASS_NAMES  # akiec .. vasc


@dataclass
class FeatureBundle:
    image_ids: np.ndarray
    lesion_ids: np.ndarray
    features: np.ndarray  # (N, 512)
    probs: np.ndarray  # (N, 7)
    labels: np.ndarray  # (N,) int in CLASS_NAMES order
    states: np.ndarray  # (N, 519) = features || probs
    meta: pd.DataFrame


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_ham_skin_rl_bundle(
    skin_rl_dir: Path | None = None,
    metadata_path: Path | None = None,
) -> FeatureBundle:
    """Align Skin_RL vectors with HAM metadata via sorted image_id order."""
    root = _project_root()
    skin_rl_dir = Path(skin_rl_dir or root / "data" / "skin_rl")
    metadata_path = Path(
        metadata_path
        or root / "data" / "raw" / "HAM10000_metadata.tab"
    )

    features = np.load(skin_rl_dir / "nmed_rn34_ham10k_vectors.npy")
    vdb = pd.read_csv(skin_rl_dir / "vectorDB.csv")
    meta = pd.read_csv(metadata_path, sep="\t")
    meta = meta.sort_values("image_id").reset_index(drop=True)

    if len(features) != len(vdb) or len(vdb) != len(meta):
        raise ValueError(
            f"Length mismatch: features={len(features)} vdb={len(vdb)} meta={len(meta)}"
        )

    vdb_dx = vdb["dx"].replace({"scc": "akiec"})
    if not (vdb_dx.values == meta["dx"].astype(str).values).all():
        raise ValueError("dx mismatch after sorting metadata by image_id")

    probs = vdb[PROB_COLS].to_numpy(dtype=np.float32)
    label_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    labels = np.array([label_to_idx[x] for x in vdb_dx], dtype=np.int64)
    states = np.concatenate([features.astype(np.float32), probs], axis=1)

    return FeatureBundle(
        image_ids=meta["image_id"].to_numpy(),
        lesion_ids=meta["lesion_id"].to_numpy(),
        features=features.astype(np.float32),
        probs=probs,
        labels=labels,
        states=states,
        meta=meta,
    )


def lesion_level_split(
    lesion_ids: np.ndarray,
    labels: np.ndarray,
    val_fraction: float = 0.2,
    seed: int = 111,
) -> tuple[np.ndarray, np.ndarray]:
    """Train/val indices with no lesion_id shared across splits."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.arange(len(labels)), labels, groups=lesion_ids))
    return train_idx.astype(np.int64), val_idx.astype(np.int64)


@dataclass
class OOFBundle:
    """Phase 3a OOF CNN outputs (probs + uncertainty)."""

    image_ids: np.ndarray
    labels: np.ndarray
    probs: np.ndarray
    pred_entropy: np.ndarray
    mutual_info: np.ndarray
    lesion_ids: np.ndarray | None = None
    oof_fold: np.ndarray | None = None
    meta: pd.DataFrame | None = None

    @property
    def states_probs(self) -> np.ndarray:
        return self.probs.astype(np.float32)

    @property
    def states_probs_unc(self) -> np.ndarray:
        return np.concatenate(
            [
                self.probs.astype(np.float32),
                self.pred_entropy.astype(np.float32)[:, None],
                self.mutual_info.astype(np.float32)[:, None],
            ],
            axis=1,
        )


def load_oof_bundle(
    split: str = "ham",
    features_dir: Path | None = None,
    metadata_path: Path | None = None,
    source: str = "oof",
) -> OOFBundle:
    """Load `features/{source}/{ham,isic_test}/bundle.npz` (source: oof | oof_cal | oof_prior)."""
    root = _project_root()
    features_dir = Path(features_dir or root / "features" / source)
    path = features_dir / ("ham" if split == "ham" else "isic_test") / "bundle.npz"
    z = np.load(path, allow_pickle=False)
    image_ids = z["image_ids"].astype(str)
    labels = z["labels"].astype(np.int64)
    lesion_ids = None
    meta = None
    if split == "ham":
        metadata_path = Path(metadata_path or root / "data" / "raw" / "HAM10000_metadata.tab")
        meta = pd.read_csv(metadata_path, sep="\t")
        meta = meta.set_index("image_id").loc[image_ids].reset_index()
        lesion_ids = meta["lesion_id"].astype(str).to_numpy()
    elif split == "isic_test":
        gt = pd.read_csv(root / "data" / "raw" / "ISIC2018_Task3_Test_GroundTruth.tab", sep="\t")
        gt = gt.set_index("image_id").loc[image_ids].reset_index()
        meta = gt
        lesion_ids = gt["lesion_id"].astype(str).to_numpy()
    return OOFBundle(
        image_ids=image_ids,
        labels=labels,
        probs=z["mean_probs"].astype(np.float32),
        pred_entropy=z["pred_entropy"].astype(np.float32),
        mutual_info=z["mutual_info"].astype(np.float32),
        lesion_ids=lesion_ids,
        oof_fold=z["oof_fold"].astype(np.int64) if "oof_fold" in z.files else None,
        meta=meta,
    )


def load_isic_test_bundle(
    features_dir: Path | None = None,
    gt_path: Path | None = None,
    drop_easter_egg: bool = True,
) -> FeatureBundle:
    """Load cached ISIC 2018 test features produced by scripts/extract_features.py."""
    root = _project_root()
    features_dir = Path(features_dir or root / "features" / "isic2018_test")
    gt_path = Path(gt_path or root / "data" / "raw" / "ISIC2018_Task3_Test_GroundTruth.tab")

    cache = np.load(features_dir / "features.npz", allow_pickle=False)
    image_ids = cache["image_ids"].astype(str)
    features = cache["features"].astype(np.float32)
    probs = cache["probs"].astype(np.float32)

    gt = pd.read_csv(gt_path, sep="\t")
    gt = gt.set_index("image_id").loc[image_ids].reset_index()
    if drop_easter_egg:
        keep = gt["image_id"] != "ISIC_0035068"
        gt = gt.loc[keep].reset_index(drop=True)
        image_ids = image_ids[keep.to_numpy()]
        features = features[keep.to_numpy()]
        probs = probs[keep.to_numpy()]

    label_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    labels = np.array([label_to_idx[x] for x in gt["dx"].astype(str)], dtype=np.int64)
    states = np.concatenate([features, probs], axis=1)
    return FeatureBundle(
        image_ids=image_ids,
        lesion_ids=gt["lesion_id"].to_numpy(),
        features=features,
        probs=probs,
        labels=labels,
        states=states,
        meta=gt,
    )
