#!/usr/bin/env python3
"""Test whether Skin_RL HAM features were scaled by part folder size (~5000), not 10015."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import QNetwork
from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle
from src.evaluation.metrics import evaluate_predictions
from src.features.extract_resnet34 import extract_folder, pick_device
from src.rewards import DIAGNOSIS_REWARD_TABLE, diagnosis_reward

PART1_STEMS = set(
    (ROOT / "results/raw/phase1_diagnostics/ham_part1_image_ids.txt").read_text().splitlines()
)
PART2_STEMS = set(
    (ROOT / "results/raw/phase1_diagnostics/ham_part2_image_ids.txt").read_text().splitlines()
)


def part_of(image_id: str) -> str:
    if image_id in PART1_STEMS:
        return "part_1"
    if image_id in PART2_STEMS:
        return "part_2"
    raise KeyError(image_id)


def part_divisor(part: str) -> float:
    return 5000.0 if part == "part_1" else 5015.0


def domain_auroc(feats_a: np.ndarray, feats_b: np.ndarray, seed: int = 0) -> dict:
    x = np.concatenate([feats_a, feats_b], axis=0)
    y = np.concatenate([np.zeros(len(feats_a)), np.ones(len(feats_b))]).astype(np.int64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(x, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, solver="lbfgs"))
        clf.fit(x[tr], y[tr])
        aucs.append(float(roc_auc_score(y[te], clf.predict_proba(x[te])[:, 1])))
    return {"fold_aurocs": aucs, "auroc_mean": float(np.mean(aucs)), "auroc_std": float(np.std(aucs, ddof=1))}


@torch.no_grad()
def predict(q_net, states, device):
    q_net.eval()
    preds = []
    for i in range(0, len(states), 256):
        s = torch.tensor(states[i : i + 256], dtype=torch.float32, device=device)
        preds.append(torch.argmax(q_net(s), dim=1).cpu().numpy())
    return np.concatenate(preds)


def malignant_mismanagement(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of MEL/BCC/AKIEC not predicted as themselves (strict class match).

    For diagnosis setting: mismanaged malignant = true mel/bcc/akiec with wrong label.
    """
    mal = {0, 1, 4}  # akiec, bcc, mel in CLASS_NAMES order
    mask = np.isin(y_true, list(mal))
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(y_true[mask] != y_pred[mask]))


def main() -> None:
    out = ROOT / "results" / "raw" / "phase1_diagnostics"
    out.mkdir(parents=True, exist_ok=True)

    ham = load_ham_skin_rl_bundle()
    assert set(ham.image_ids) == PART1_STEMS | PART2_STEMS

    # --- 1) extractor check with per-part divisor ---
    n, seed = 500, 0
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(ham.image_ids), size=n, replace=False))
    ids = ham.image_ids[idx]
    cached_f = ham.features[idx]
    cached_p = ham.probs[idx]

    staging = out / "_ham_extract_subset_scale"
    if staging.exists():
        for p in staging.glob("*"):
            p.unlink()
    staging.mkdir(parents=True, exist_ok=True)
    img_dir = ROOT / "data" / "raw" / "HAM10000_images"
    for i in ids:
        dst = staging / f"{i}.jpg"
        if not dst.exists():
            dst.symlink_to(img_dir / f"{i}.jpg")

    device = pick_device()
    # Extract with divisor=1 (raw TTA sum), then apply per-part divisors offline
    feats_sum, probs, out_ids = extract_folder(
        staging,
        ROOT / "third_party/dermatoscopy_resnet34_nmed_2020/model_last_epoch_34_torchvision0_3_state.ptw",
        feature_divisor=1.0,
        device=device,
        batch_size=32,
    )
    order = [list(out_ids).index(i) for i in ids]
    feats_sum = feats_sum[order]
    probs = probs[order]

    rows = []
    ratios_10015 = []
    ratios_part = []
    cors_part = []
    for i, image_id in enumerate(ids):
        part = part_of(image_id)
        div = part_divisor(part)
        ours_10015 = feats_sum[i] / 10015.0
        ours_part = feats_sum[i] / div
        c = cached_f[i]
        n_c = np.linalg.norm(c) + 1e-12
        ratios_10015.append(float(np.linalg.norm(ours_10015) / n_c))
        ratios_part.append(float(np.linalg.norm(ours_part) / n_c))
        if np.linalg.norm(ours_part) > 1e-12:
            cors_part.append(float(np.corrcoef(ours_part, c)[0, 1]))
        rows.append({"image_id": image_id, "part": part, "divisor": div})

    n_part1 = sum(1 for r in rows if r["part"] == "part_1")
    n_part2 = sum(1 for r in rows if r["part"] == "part_2")
    extractor_part = {
        "n": n,
        "n_part_1": n_part1,
        "n_part_2": n_part2,
        "norm_ratio_divisor_10015_mean": float(np.mean(ratios_10015)),
        "norm_ratio_divisor_10015_median": float(np.median(ratios_10015)),
        "norm_ratio_per_part_divisor_mean": float(np.mean(ratios_part)),
        "norm_ratio_per_part_divisor_median": float(np.median(ratios_part)),
        "norm_ratio_per_part_by_part": {
            "part_1": float(
                np.mean([ratios_part[i] for i, r in enumerate(rows) if r["part"] == "part_1"])
            ),
            "part_2": float(
                np.mean([ratios_part[i] for i, r in enumerate(rows) if r["part"] == "part_2"])
            ),
        },
        "feat_corr_per_part_divisor_mean": float(np.mean(cors_part)),
        "feat_corr_per_part_divisor_median": float(np.median(cors_part)),
        "prob_mae": float(np.mean(np.abs(probs - cached_p))),
        "argmax_agree": float((probs.argmax(1) == cached_p.argmax(1)).mean()),
        "part_membership_note": "part_1 = ISIC_0024306..0029305 (5000); part_2 = rest (5015)",
    }
    (out / "extractor_scale_hypothesis.json").write_text(json.dumps(extractor_part, indent=2))

    # --- 2) rescale ISIC test features ---
    test = load_isic_test_bundle()
    scale = 10015.0 / 5000.0  # divisor≈5000 equivalent
    test_f_rescaled = test.features * scale
    test_states_rescaled = np.concatenate([test_f_rescaled, test.probs], axis=1).astype(np.float32)

    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, val_fraction=0.2, seed=111)
    ham_val_f = ham.features[val_idx]

    domain = {
        "scale_factor": scale,
        "formula": "isic_features_rescaled = isic_features_div10015 * (10015/5000)",
        "feat_l2_ham_val_mean": float(np.linalg.norm(ham_val_f, axis=1).mean()),
        "feat_l2_isic_orig_mean": float(np.linalg.norm(test.features, axis=1).mean()),
        "feat_l2_isic_rescaled_mean": float(np.linalg.norm(test_f_rescaled, axis=1).mean()),
        "domain_auroc_orig": domain_auroc(ham_val_f, test.features),
        "domain_auroc_rescaled": domain_auroc(ham_val_f, test_f_rescaled),
    }
    (out / "domain_classifier_rescaled.json").write_text(json.dumps(domain, indent=2))

    # --- 3) eval Phase-1 checkpoints on rescaled test ---
    ckpt_root = ROOT / "results" / "raw" / "phase1_onestep_dqn"
    device_t = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    seed_rows = []
    for seed in range(5):
        q = QNetwork(512, 7, 7, 0.05).to(device_t)
        q.load_state_dict(torch.load(ckpt_root / f"seed_{seed}" / "q_network.pt", map_location=device_t, weights_only=True))
        pred = predict(q, test_states_rescaled, device_t)
        m = evaluate_predictions(test.labels, pred)
        m["malignant_mismanagement"] = malignant_mismanagement(test.labels, pred)
        # also original-scale for reference
        pred0 = predict(q, test.states, device_t)
        m0 = evaluate_predictions(test.labels, pred0)
        seed_rows.append(
            {
                "seed": seed,
                "rescaled": {
                    "balanced_accuracy": m["balanced_accuracy"],
                    "accuracy": m["accuracy"],
                    "mel_sensitivity": m["mel_sensitivity"],
                    "bcc_sensitivity": m["bcc_sensitivity"],
                    "mean_reward": m["mean_reward"],
                    "malignant_mismanagement": m["malignant_mismanagement"],
                },
                "original_scale": {
                    "balanced_accuracy": m0["balanced_accuracy"],
                    "mel_sensitivity": m0["mel_sensitivity"],
                    "bcc_sensitivity": m0["bcc_sensitivity"],
                    "mean_reward": m0["mean_reward"],
                },
            }
        )

    def mean_std(key_path):
        vals = []
        for r in seed_rows:
            d = r
            for k in key_path:
                d = d[k]
            vals.append(d)
        a = np.array(vals, dtype=float)
        return {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "values": vals}

    ckpt_eval = {
        "scale_factor": scale,
        "seeds": seed_rows,
        "summary_rescaled": {
            "balanced_accuracy": mean_std(["rescaled", "balanced_accuracy"]),
            "mel_sensitivity": mean_std(["rescaled", "mel_sensitivity"]),
            "bcc_sensitivity": mean_std(["rescaled", "bcc_sensitivity"]),
            "mean_reward": mean_std(["rescaled", "mean_reward"]),
            "malignant_mismanagement": mean_std(["rescaled", "malignant_mismanagement"]),
        },
        "summary_original": {
            "balanced_accuracy": mean_std(["original_scale", "balanced_accuracy"]),
            "mel_sensitivity": mean_std(["original_scale", "mel_sensitivity"]),
            "bcc_sensitivity": mean_std(["original_scale", "bcc_sensitivity"]),
            "mean_reward": mean_std(["original_scale", "mean_reward"]),
        },
    }
    (out / "checkpoints_on_rescaled_test.json").write_text(json.dumps(ckpt_eval, indent=2))

    print(json.dumps({"extractor_part": extractor_part, "domain": domain, "ckpt_summary_rescaled": ckpt_eval["summary_rescaled"]}, indent=2))


if __name__ == "__main__":
    main()
