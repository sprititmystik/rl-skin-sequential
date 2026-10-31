#!/usr/bin/env python3
"""Prior-correct each ISIC fold; standardise entropy/MI with existing HAM-train stats.

Reads features/oof/isic_test_folds/, writes features/oof_prior/isic_test_folds/.
Prior and standardisation stats taken from phase3d prior_report / rebuild from HAM oof.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cnn.calibration import class_prior, entropy, prior_correct
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.rewards import CLASS_NAMES

SPLIT_SEED = 111
VAL_FRACTION = 0.2


def main() -> None:
    ham = load_oof_bundle("ham", source="oof")
    assert ham.lesion_ids is not None
    train_idx, _ = lesion_level_split(ham.lesion_ids, ham.labels, VAL_FRACTION, SPLIT_SEED)
    prior = class_prior(ham.labels[train_idx])

    # Match build_oof_prior.py standardisation (entropy of prior-corrected HAM probs)
    ham_adj = prior_correct(ham.probs, prior)
    ham_ent = entropy(ham_adj)
    ent_mu = float(ham_ent[train_idx].mean())
    ent_sd = float(ham_ent[train_idx].std() + 1e-8)
    mi_mu = float(ham.mutual_info[train_idx].mean())
    mi_sd = float(ham.mutual_info[train_idx].std() + 1e-8)

    src = ROOT / "features" / "oof" / "isic_test_folds"
    dst = ROOT / "features" / "oof_prior" / "isic_test_folds"
    dst.mkdir(parents=True, exist_ok=True)
    z = np.load(src / "folds.npz", allow_pickle=False)
    fold_means = z["fold_means"].astype(np.float64)
    fold_mis_raw = z["fold_mis"].astype(np.float64)
    image_ids = z["image_ids"].astype(str)
    labels = z["labels"].astype(np.int64)

    n_folds = fold_means.shape[0]
    prior_means = np.zeros_like(fold_means, dtype=np.float32)
    prior_ents_raw = np.zeros((n_folds, len(labels)), dtype=np.float32)
    prior_ents_std = np.zeros_like(prior_ents_raw)
    prior_mis_std = np.zeros_like(prior_ents_raw)

    for k in range(n_folds):
        p = prior_correct(fold_means[k], prior)
        e = entropy(p)
        prior_means[k] = p.astype(np.float32)
        prior_ents_raw[k] = e.astype(np.float32)
        prior_ents_std[k] = ((e - ent_mu) / ent_sd).astype(np.float32)
        prior_mis_std[k] = ((fold_mis_raw[k] - mi_mu) / mi_sd).astype(np.float32)
        fold_dir = dst / f"fold_{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            fold_dir / "bundle.npz",
            image_ids=image_ids,
            labels=labels,
            mean_probs=prior_means[k],
            pred_entropy=prior_ents_std[k],
            mutual_info=prior_mis_std[k],
            pred_entropy_raw=prior_ents_raw[k],
            mutual_info_raw=fold_mis_raw[k].astype(np.float32),
            class_names=np.array(CLASS_NAMES),
        )
        print("Wrote", fold_dir / "bundle.npz")

    np.savez_compressed(
        dst / "folds.npz",
        image_ids=image_ids,
        labels=labels,
        fold_means=prior_means,
        fold_ents=prior_ents_std,
        fold_mis=prior_mis_std,
        fold_ents_raw=prior_ents_raw,
        fold_mis_raw=fold_mis_raw.astype(np.float32),
        class_names=np.array(CLASS_NAMES),
    )
    meta = {
        "prior_rl_train": {CLASS_NAMES[i]: float(prior[i]) for i in range(7)},
        "standardisation": {
            "entropy_mean": ent_mu,
            "entropy_sd": ent_sd,
            "mi_mean": mi_mu,
            "mi_sd": mi_sd,
            "source": "HAM RL-train prior-corrected (same as build_oof_prior.py)",
        },
        "n_folds": n_folds,
        "n": int(len(labels)),
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Wrote", dst / "folds.npz")


if __name__ == "__main__":
    main()
