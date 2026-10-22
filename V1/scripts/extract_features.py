#!/usr/bin/env python3
"""Extract ResNet-34 features + softmax probs for a folder of images."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.extract_resnet34 import extract_folder, pick_device


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    image_dir = ROOT / cfg["image_dir"]
    weights = ROOT / cfg["weights_path"]
    params = ROOT / cfg["params_path"]
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device()
    print(f"device={device} images={image_dir}")
    t0 = time.time()
    features, probs, image_ids = extract_folder(
        image_dir=image_dir,
        weights_path=weights,
        params_path=params,
        batch_size=int(cfg.get("batch_size", 32)),
        device=device,
        feature_divisor=float(cfg.get("feature_divisor", 10015)),
    )
    elapsed = time.time() - t0
    np.savez_compressed(
        out_dir / "features.npz",
        features=features,
        probs=probs,
        image_ids=np.array(image_ids),
    )
    meta = {
        "run_id": cfg.get("run_id"),
        "n": int(len(image_ids)),
        "feature_shape": list(features.shape),
        "prob_shape": list(probs.shape),
        "device": str(device),
        "wall_clock_sec": elapsed,
        "weights_path": str(weights),
    }
    (out_dir / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/extract_features.py configs/phase1_extract_isic_test.yaml")
        sys.exit(1)
    main(sys.argv[1])
