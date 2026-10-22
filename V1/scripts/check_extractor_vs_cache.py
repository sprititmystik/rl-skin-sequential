#!/usr/bin/env python3
"""Re-extract ~500 HAM images and compare to Skin_RL cached feature rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ham_features import load_ham_skin_rl_bundle
from src.features.extract_resnet34 import extract_folder, pick_device


def main(n: int = 500, seed: int = 0) -> None:
    out = ROOT / "results" / "raw" / "phase1_diagnostics"
    out.mkdir(parents=True, exist_ok=True)

    ham = load_ham_skin_rl_bundle()
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(ham.image_ids), size=n, replace=False))
    ids = ham.image_ids[idx]
    cached_f = ham.features[idx]
    cached_p = ham.probs[idx]

    img_dir = ROOT / "data" / "raw" / "HAM10000_images"
    # extract_folder sorts by filename; build a temp list dir via symlinks is heavy —
    # instead extract whole folder subset by copying paths into a staging dir of links.
    staging = out / "_ham_extract_subset"
    if staging.exists():
        for p in staging.glob("*"):
            p.unlink()
    staging.mkdir(parents=True, exist_ok=True)
    for i in ids:
        src = img_dir / f"{i}.jpg"
        dst = staging / f"{i}.jpg"
        if not dst.exists():
            dst.symlink_to(src)

    device = pick_device()
    feats, probs, out_ids = extract_folder(
        staging,
        ROOT / "third_party/dermatoscopy_resnet34_nmed_2020/model_last_epoch_34_torchvision0_3_state.ptw",
        feature_divisor=10015.0,
        device=device,
        batch_size=32,
    )
    order = [list(out_ids).index(i) for i in ids]
    feats = feats[order]
    probs = probs[order]

    # per-row correlation of 512-d vectors
    cors = []
    ratios = []
    for a, b in zip(feats, cached_f):
        if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
            cors.append(np.nan)
            ratios.append(np.nan)
            continue
        cors.append(float(np.corrcoef(a, b)[0, 1]))
        ratios.append(float(np.linalg.norm(a) / (np.linalg.norm(b) + 1e-12)))

    report = {
        "n": int(n),
        "seed": seed,
        "device": str(device),
        "feature_divisor": 10015.0,
        "feat_corr_mean": float(np.nanmean(cors)),
        "feat_corr_median": float(np.nanmedian(cors)),
        "feat_corr_std": float(np.nanstd(cors)),
        "norm_ratio_ours_over_cached_mean": float(np.nanmean(ratios)),
        "norm_ratio_ours_over_cached_median": float(np.nanmedian(ratios)),
        "norm_ratio_std": float(np.nanstd(ratios)),
        "feat_mae": float(np.mean(np.abs(feats - cached_f))),
        "prob_mae": float(np.mean(np.abs(probs - cached_p))),
        "argmax_agree": float((probs.argmax(1) == cached_p.argmax(1)).mean()),
        "cached_feat_absmax": float(np.abs(cached_f).max()),
        "ours_feat_absmax": float(np.abs(feats).max()),
    }
    (out / "extractor_vs_cache.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    main(n=n)
