#!/usr/bin/env python3
"""F4 panels (b)/(c): 4f-C c=0.05 metadata request rate by CNN max-p bin and true class.

Writes results/raw/phase5_request_bins.json (no raw images required beyond existing features).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.double_dqn import select_action_masked
from src.agents.dqn import ResidualQNetwork
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.data.metadata_features import MetadataEncoder
from src.envs.sequential_diagnosis import (
    ACT_REQUEST_META,
    N_ACTIONS,
    SequentialDiagnosisEnv,
)

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
BIN_EDGES = [0.0, 0.4, 0.55, 0.7, 0.85, 1.01]
BIN_LABELS = ["<0.4", "0.4–0.55", "0.55–0.7", "0.7–0.85", "≥0.85"]


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


def fit_logit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0)).fit(X, y)


@torch.no_grad()
def meta_flags(q, env, indices, device):
    flags = np.zeros(len(indices), dtype=np.float64)
    for j, i in enumerate(indices):
        obs, _ = env.reset(options={"index": int(i)})
        done = False
        did = False
        while not done:
            a = select_action_masked(q, obs, 0.0, env.action_masks(), device)
            obs, _, done, _, _ = env.step(a)
            if a == ACT_REQUEST_META:
                did = True
        flags[j] = float(did)
    return flags


def rates_by_bin(maxp, flags, edges=BIN_EDGES):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (maxp >= lo) & (maxp < hi)
        out.append(float(flags[m].mean()) if m.any() else float("nan"))
    return out


def rates_by_class(y, flags):
    return [float(flags[y == k].mean()) if (y == k).any() else float("nan") for k in range(7)]


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham", source="oof_prior")
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    probs_a, probs_b = fused["probs_a"], fused["probs_b"]
    enc = MetadataEncoder.fit(ham.meta)
    clf_a = fit_logit(log_probs(ham.probs), ham.labels)
    clf_b = fit_logit(np.concatenate([log_probs(ham.probs), enc.transform(ham.meta)], axis=1), ham.labels)

    ckpt = ROOT / "results/raw/phase4f_c_c0p05/seed_0/q_network.pt"
    q = ResidualQNetwork(12, 0, N_ACTIONS, 0.05)
    q.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    q = q.to(device).eval()

    ham_env = SequentialDiagnosisEnv(
        probs_a,
        ham.labels,
        np.zeros((len(ham.labels), 0), np.float32),
        ham.pred_entropy,
        ham.mutual_info,
        info_cost=0.05,
        max_steps=3,
        seed=0,
        state_mode="fused",
        probs_b=probs_b,
    )
    print("HAM val rollout…")
    ham_flags = meta_flags(q, ham_env, val_idx, device)
    ham_maxp = ham.probs[val_idx].max(axis=1)
    ham_y = ham.labels[val_idx]

    folds = np.load(ROOT / "features/oof_prior/isic_test_folds/folds.npz")
    y = folds["labels"].astype(np.int64)
    ids = folds["image_ids"].astype(str)
    isic = load_oof_bundle("isic_test", source="oof_prior")
    m_isic = enc.transform(isic.meta.set_index("image_id").loc[ids].reset_index())
    # fold 0 representative
    f = 0
    pa = clf_a.predict_proba(log_probs(folds["fold_means"][f])).astype(np.float32)
    pb = clf_b.predict_proba(np.concatenate([log_probs(folds["fold_means"][f]), m_isic], 1)).astype(np.float32)
    isic_env = SequentialDiagnosisEnv(
        pa,
        y,
        np.zeros((len(y), 0), np.float32),
        folds["fold_ents"][f],
        folds["fold_mis"][f],
        info_cost=0.05,
        max_steps=3,
        seed=0,
        state_mode="fused",
        probs_b=pb,
    )
    print("ISIC fold-0 rollout…")
    isic_flags = meta_flags(q, isic_env, np.arange(len(y)), device)
    isic_maxp = folds["fold_means"][f].max(axis=1)

    out = {
        "agent": "phase4f_c_c0p05/seed_0",
        "info_cost": 0.05,
        "bin_labels": BIN_LABELS,
        "class_names": CLASS_NAMES,
        "ham_by_maxp": rates_by_bin(ham_maxp, ham_flags),
        "isic_by_maxp": rates_by_bin(isic_maxp, isic_flags),
        "ham_by_class": rates_by_class(ham_y, ham_flags),
        "isic_by_class": rates_by_class(y, isic_flags),
        "ham_overall": float(ham_flags.mean()),
        "isic_overall": float(isic_flags.mean()),
        "n_ham": int(len(val_idx)),
        "n_isic": int(len(y)),
    }
    path = ROOT / "results/raw/phase5_request_bins.json"
    path.write_text(json.dumps(out, indent=2))
    print("Wrote", path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
