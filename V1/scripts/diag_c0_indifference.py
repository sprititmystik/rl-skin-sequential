#!/usr/bin/env python3
"""c=0 indifference diagnostic: request rate where metadata changes E[R] vs where it doesn't."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.double_dqn import select_action_masked
from src.agents.dqn import QNetwork
from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.data.metadata_features import MetadataEncoder
from src.envs.sequential_diagnosis import ACT_REQUEST_META, N_ACTIONS, SequentialDiagnosisEnv
from src.rewards import DIAGNOSIS_REWARD_TABLE

T7 = DIAGNOSIS_REWARD_TABLE


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham", source="oof_prior")
    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    val_idx = np.asarray(val_idx)
    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    pred_a = expected_reward_predict(fused["probs_a"][val_idx], T7)
    pred_b = expected_reward_predict(fused["probs_b"][val_idx], T7)
    changes = pred_a != pred_b

    enc = MetadataEncoder.fit(ham.meta.iloc[lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)[0]])
    meta_all = enc.transform(ham.meta)
    env = SequentialDiagnosisEnv(
        ham.probs, ham.labels, meta_all, ham.pred_entropy, ham.mutual_info, info_cost=0.0, max_steps=3, seed=0
    )
    obs_dim = env.obs_dim
    ckpt_root = ROOT / "results/raw/phase4b_seq_ddqn_c0"
    per_seed = []
    for sd in sorted(ckpt_root.glob("seed_*")):
        if not (sd / "q_network.pt").exists():
            continue
        q = QNetwork(obs_dim, 0, N_ACTIONS, 0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        requested = np.zeros(len(val_idx), dtype=bool)
        for j, idx in enumerate(val_idx):
            obs, _ = env.reset(options={"index": int(idx)})
            done = False
            did_meta = False
            while not done:
                mask = env.action_masks()
                a = select_action_masked(q, obs, 0.0, mask, device)
                obs, r, done, _, _ = env.step(a)
                if a == ACT_REQUEST_META:
                    did_meta = True
            requested[j] = did_meta
        row = {
            "seed": int(sd.name.split("_")[1]),
            "n_change": int(changes.sum()),
            "n_same": int((~changes).sum()),
            "request_rate_when_changes": float(requested[changes].mean()) if changes.any() else float("nan"),
            "request_rate_when_same": float(requested[~changes].mean()) if (~changes).any() else float("nan"),
            "overall_request_rate": float(requested.mean()),
            "frac_decisions_change": float(changes.mean()),
        }
        per_seed.append(row)
        print(row)

    summary = {
        "note": "At c=0, expect high request rate where fused E[R] decision changes with metadata, ~arbitrary where indifferent.",
        "frac_val_decisions_change": float(changes.mean()),
        "per_seed": per_seed,
        "mean_request_rate_when_changes": float(np.mean([r["request_rate_when_changes"] for r in per_seed])),
        "mean_request_rate_when_same": float(np.mean([r["request_rate_when_same"] for r in per_seed])),
    }
    out = ROOT / "results/raw/phase4b_c0_indifference"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("overall: change→", summary["mean_request_rate_when_changes"], "same→", summary["mean_request_rate_when_same"])
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
