#!/usr/bin/env python3
"""Phase 4d: HAM-side head-to-head — 4b raw-meta DDQN vs rate-matched gated on RL val.

In-domain check: does DDQN ≈ gated on held-out HAM (lesion split), with losses only under HAM→ISIC?
"""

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
from src.envs.sequential_diagnosis import (
    ACT_REFER,
    ACT_REQUEST_META,
    ACT_REQUEST_UNC,
    N_ACTIONS,
    N_DIAG,
    SequentialDiagnosisEnv,
)
from src.evaluation.metrics import evaluate_predictions, summarize_metrics
from src.rewards import DIAGNOSIS_REWARD_TABLE, reward_table_with_refer

T7 = DIAGNOSIS_REWARD_TABLE
RT = reward_table_with_refer(-1.0)
COSTS = [0.0, 0.05, 0.1, 0.25, 2.0]
COST_TAGS = {0.0: "0", 0.05: "0p05", 0.1: "0p1", 0.25: "0p25", 2.0: "2"}


@torch.no_grad()
def agent_rollout(q, env, indices, info_cost, device):
    preds, costs, meta_req, table_r = [], [], [], []
    for idx in indices:
        obs, info = env.reset(options={"index": int(idx)})
        label = int(info["label"])
        ep_cost = 0.0
        did_meta = False
        pred = None
        done = False
        while not done:
            mask = env.action_masks()
            a = select_action_masked(q, obs, 0.0, mask, device)
            obs, r, done, _, _ = env.step(a)
            if a == ACT_REQUEST_META:
                did_meta = True
                ep_cost += info_cost
            elif a == ACT_REQUEST_UNC:
                ep_cost += info_cost
            elif a == ACT_REFER:
                pred = 7
            elif a < N_DIAG:
                pred = a
        if pred is None:
            pred = 7
        preds.append(pred)
        table_r.append(float(env.refer_reward if pred == 7 else T7[label, pred]))
        costs.append(ep_cost)
        meta_req.append(float(did_meta))
    preds = np.asarray(preds, dtype=np.int64)
    labels = env.labels[indices]
    m = dict(evaluate_predictions(labels, preds, reward_table=RT))
    m["mean_info_cost"] = float(np.mean(costs))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def gated_on_val(y, pred_a, pred_b, max_er, theta, c):
    req = max_er < theta
    preds = np.where(req, pred_b, pred_a)
    m = dict(evaluate_predictions(y, preds, reward_table=T7))
    req_rate = float(req.mean())
    m["metadata_request_rate"] = req_rate
    m["mean_info_cost"] = float(c * req_rate)
    m["mean_net_reward"] = float(m["mean_reward"] - m["mean_info_cost"])
    m["mean_table_reward_raw"] = float(m["mean_reward"])
    return m


def pack_summary(rows):
    keys = [
        "mean_net_reward",
        "mean_table_reward_raw",
        "mel_sensitivity",
        "malignant_mismanagement",
        "metadata_request_rate",
        "refer_rate",
    ]
    out = {}
    for k in keys:
        if k not in rows[0]:
            continue
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
            "values": vals.tolist(),
        }
    return out


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham", source="oof_prior")
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    train_idx = np.asarray(train_idx)
    val_idx = np.asarray(val_idx)

    enc = MetadataEncoder.fit(ham.meta.iloc[train_idx])
    meta_all = enc.transform(ham.meta)
    obs_dim = 7 + enc.n_features + 1 + 2 + 1 + 1

    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    pa = fused["probs_a"]
    pb = fused["probs_b"]
    y_all = fused["labels"]
    pred_a = expected_reward_predict(pa[val_idx], T7)
    pred_b = expected_reward_predict(pb[val_idx], T7)
    max_er = (pa[val_idx] @ T7.astype(np.float64)).max(axis=1)
    y_val = y_all[val_idx]

    env = SequentialDiagnosisEnv(
        ham.probs,
        ham.labels,
        meta_all,
        ham.pred_entropy,
        ham.mutual_info,
        info_cost=0.0,
        max_steps=3,
        seed=0,
        state_mode="raw_meta",
    )

    out = ROOT / "results" / "raw" / "phase4d_ham_h2h"
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    for c in COSTS:
        tag = COST_TAGS[c]
        rid = f"phase4b_seq_ddqn_c{tag}"
        ckpt = ROOT / "results" / "raw" / rid
        if not ckpt.exists():
            print("missing", rid)
            continue
        summ = json.loads((ckpt / "summary.json").read_text())
        agent_val_req = float(summ.get("val_metadata_request_rate_mean", 0.0))
        if agent_val_req <= 0:
            theta = float(max_er.min() - 1)
        elif agent_val_req >= 1:
            theta = float(max_er.max() + 1)
        else:
            theta = float(np.quantile(max_er, agent_val_req))

        env.info_cost = c
        seed_rows = []
        for sd in sorted(ckpt.glob("seed_*")):
            if not (sd / "q_network.pt").exists():
                continue
            q = QNetwork(obs_dim, 0, N_ACTIONS, 0.05).to(device)
            q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
            q.eval()
            m = agent_rollout(q, env, val_idx, c, device)
            seed_rows.append(m)
            print(f"c={c} {sd.name}: netR={m['mean_net_reward']:.3f} meta={m['metadata_request_rate']:.3f}")

        gated = gated_on_val(y_val, pred_a, pred_b, max_er, theta, c)
        never = gated_on_val(y_val, pred_a, pred_b, max_er, max_er.min() - 1, c)
        always = gated_on_val(y_val, pred_a, pred_b, max_er, max_er.max() + 1, c)
        # fix never/always rates
        never = dict(evaluate_predictions(y_val, pred_a, reward_table=T7))
        never["mean_net_reward"] = float(never["mean_reward"])
        never["metadata_request_rate"] = 0.0
        never["mean_info_cost"] = 0.0
        always = dict(evaluate_predictions(y_val, pred_b, reward_table=T7))
        always["metadata_request_rate"] = 1.0
        always["mean_info_cost"] = float(c)
        always["mean_net_reward"] = float(always["mean_reward"] - c)

        agent_sum = pack_summary(seed_rows) if seed_rows else None
        results[str(c)] = {
            "agent_summary": agent_sum,
            "agent_seeds": seed_rows,
            "gated_matched": {
                k: float(gated[k])
                for k in (
                    "mean_net_reward",
                    "mean_reward",
                    "mel_sensitivity",
                    "malignant_mismanagement",
                    "metadata_request_rate",
                    "mean_info_cost",
                )
                if k in gated
            },
            "never": {
                "mean_net_reward": never["mean_net_reward"],
                "mel_sensitivity": float(never["mel_sensitivity"]),
                "malignant_mismanagement": float(never["malignant_mismanagement"]),
            },
            "always": {
                "mean_net_reward": always["mean_net_reward"],
                "mel_sensitivity": float(always["mel_sensitivity"]),
                "malignant_mismanagement": float(always["malignant_mismanagement"]),
                "mean_info_cost": always["mean_info_cost"],
            },
            "matched_theta": theta,
            "agent_val_meta_req_target": agent_val_req,
            "n_val": int(len(val_idx)),
            "n_seeds": len(seed_rows),
        }
        if agent_sum:
            print(
                f"c={c} HAM-val DDQN netR={agent_sum['mean_net_reward']['mean']:.3f}±"
                f"{agent_sum['mean_net_reward']['std']:.3f} | gated={gated['mean_net_reward']:.3f} "
                f"| never={never['mean_net_reward']:.3f} | Δ(dqn−gated)="
                f"{agent_sum['mean_net_reward']['mean'] - gated['mean_net_reward']:+.3f}"
            )

    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
