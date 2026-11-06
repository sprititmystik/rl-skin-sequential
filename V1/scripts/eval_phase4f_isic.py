#!/usr/bin/env python3
"""Phase 4f ISIC+HAM eval: arms A/B/C vs 4d fused, gated, never/always."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.double_dqn import select_action_masked
from src.agents.dqn import QNetwork, ResidualQNetwork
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
COSTS = [0.05, 0.1, 0.25]
COST_TAGS = {0.05: "0p05", 0.1: "0p1", 0.25: "0p25"}
ARMS = ["a", "b", "c"]


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


def fit_logit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0)).fit(X, y)


def load_q(path, residual, device):
    q = ResidualQNetwork(12, 0, N_ACTIONS, 0.05, reward_table=T7) if residual else QNetwork(12, 0, N_ACTIONS, 0.05)
    q = q.to(device)
    q.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    q.eval()
    return q


@torch.no_grad()
def rollout(q, env, info_cost, device):
    n = env.n
    preds = np.empty(n, dtype=np.int64)
    costs = np.zeros(n)
    meta_req = np.zeros(n)
    unc_req = np.zeros(n)
    table_r = np.zeros(n)
    for i in range(n):
        obs, info = env.reset(options={"index": i})
        label = int(info["label"])
        ep_cost = 0.0
        did_meta = did_unc = False
        pred = None
        done = False
        while not done:
            a = select_action_masked(q, obs, 0.0, env.action_masks(), device)
            obs, r, done, _, _ = env.step(a)
            if a == ACT_REQUEST_META:
                did_meta = True
                ep_cost += info_cost
            elif a == ACT_REQUEST_UNC:
                did_unc = True
                ep_cost += info_cost
            elif a == ACT_REFER:
                pred = 7
            elif a < N_DIAG:
                pred = a
        if pred is None:
            pred = 7
        preds[i] = pred
        table_r[i] = float(env.refer_reward if pred == 7 else T7[label, pred])
        costs[i] = ep_cost
        meta_req[i] = float(did_meta)
        unc_req[i] = float(did_unc)
    m = dict(evaluate_predictions(env.labels, preds, reward_table=RT))
    m["mean_info_cost"] = float(np.mean(costs))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def fold_avg_agent(q, pa_folds, pb_folds, y, ent, mi, c, device):
    rows = []
    for f in range(len(pa_folds)):
        env = SequentialDiagnosisEnv(
            pa_folds[f], y, np.zeros((len(y), 0), np.float32), ent[f], mi[f],
            info_cost=c, max_steps=3, seed=0, state_mode="fused", probs_b=pb_folds[f],
        )
        rows.append(rollout(q, env, c, device))
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, np.floating, np.integer))]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def baseline_pack(y, pred_folds, req_rate, c):
    rows = [evaluate_predictions(y, p, reward_table=T7) for p in pred_folds]
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, np.floating, np.integer))]
    m = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    m["mean_info_cost"] = float(c * req_rate)
    m["mean_net_reward"] = float(m["mean_reward"] - m["mean_info_cost"])
    m["metadata_request_rate"] = float(req_rate)
    return m


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham", source="oof_prior")
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    probs_a, probs_b = fused["probs_a"], fused["probs_b"]
    enc = MetadataEncoder.fit(ham.meta)
    clf_a = fit_logit(log_probs(ham.probs), ham.labels)
    clf_b = fit_logit(np.concatenate([log_probs(ham.probs), enc.transform(ham.meta)], axis=1), ham.labels)

    folds = np.load(ROOT / "features/oof_prior/isic_test_folds/folds.npz")
    y = folds["labels"].astype(np.int64)
    ids = folds["image_ids"].astype(str)
    isic = load_oof_bundle("isic_test", source="oof_prior")
    m_isic = enc.transform(isic.meta.set_index("image_id").loc[ids].reset_index())
    n_folds = folds["fold_means"].shape[0]
    ent, mi = folds["fold_ents"], folds["fold_mis"]
    pa_folds = [clf_a.predict_proba(log_probs(folds["fold_means"][f])).astype(np.float32) for f in range(n_folds)]
    pb_folds = [
        clf_b.predict_proba(np.concatenate([log_probs(folds["fold_means"][f]), m_isic], 1)).astype(np.float32)
        for f in range(n_folds)
    ]
    pred_a = [expected_reward_predict(p, T7) for p in pa_folds]
    pred_b = [expected_reward_predict(p, T7) for p in pb_folds]
    max_er = [(p @ T7.astype(np.float64)).max(1) for p in pa_folds]
    max_er_ham = (probs_a @ T7.astype(np.float64)).max(1)

    ham_env = SequentialDiagnosisEnv(
        probs_a, ham.labels, np.zeros((len(ham.labels), 0), np.float32),
        ham.pred_entropy, ham.mutual_info, info_cost=0.0, max_steps=3, seed=0, state_mode="fused", probs_b=probs_b,
    )

    out = ROOT / "results/raw/phase4f_eval"
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    for c in COSTS:
        tag = COST_TAGS[c]
        never = baseline_pack(y, pred_a, 0.0, c)
        always = baseline_pack(y, pred_b, 1.0, c)
        results[str(c)] = {"never": never, "always": always, "arms": {}}

        # 4d fused baseline
        d4 = ROOT / f"results/raw/phase4d_fused_ddqn_c{tag}"
        d4_rows_isic, d4_rows_ham = [], []
        d4_req = 0.0
        if (d4 / "summary.json").exists():
            d4_req = float(json.loads((d4 / "summary.json").read_text())["val_metadata_request_rate_mean"])
            for sd in sorted(d4.glob("seed_*")):
                if not (sd / "q_network.pt").exists():
                    continue
                q = load_q(sd / "q_network.pt", residual=False, device=device)
                ham_env.info_cost = c
                d4_rows_ham.append(rollout(q, ham_env, c, device))
                # restrict to val
                d4_rows_ham[-1] = rollout_metrics_val(q, ham_env, val_idx, c, device)
                d4_rows_isic.append(fold_avg_agent(q, pa_folds, pb_folds, y, ent, mi, c, device))
        results[str(c)]["fused_4d"] = {
            "isic": summarize_extra(d4_rows_isic) if d4_rows_isic else None,
            "ham_val": summarize_extra(d4_rows_ham) if d4_rows_ham else None,
            "val_meta_req": d4_req,
        }

        for arm in ARMS:
            ckpt = ROOT / f"results/raw/phase4f_{arm}_c{tag}"
            if not ckpt.exists() or not any((sd / "q_network.pt").exists() for sd in ckpt.glob("seed_*")):
                print("missing", ckpt)
                continue
            summ = json.loads((ckpt / "summary.json").read_text()) if (ckpt / "summary.json").exists() else {}
            residual = bool(summ.get("residual_q", arm in ("b", "c")))
            req = float(summ.get("val_metadata_request_rate_mean", 0.0))
            theta = float(np.quantile(max_er_ham, min(max(req, 0.0), 1.0))) if 0 < req < 1 else (
                float(max_er_ham.min() - 1) if req <= 0 else float(max_er_ham.max() + 1)
            )
            gated_preds = [np.where(max_er[f] < theta, pred_b[f], pred_a[f]) for f in range(n_folds)]
            gated = baseline_pack(y, gated_preds, float(np.mean([(max_er[f] < theta).mean() for f in range(n_folds)])), c)

            isic_rows, ham_rows = [], []
            for sd in sorted(ckpt.glob("seed_*")):
                if not (sd / "q_network.pt").exists():
                    continue
                q = load_q(sd / "q_network.pt", residual=residual, device=device)
                isic_rows.append(fold_avg_agent(q, pa_folds, pb_folds, y, ent, mi, c, device))
                ham_rows.append(rollout_metrics_val(q, ham_env, val_idx, c, device))
                print(f"c={c} arm={arm} {sd.name}: ISIC netR={isic_rows[-1]['mean_net_reward']:.3f}")

            isic_sum = summarize_extra(isic_rows)
            ham_sum = summarize_extra(ham_rows)
            d4_isic = results[str(c)]["fused_4d"]["isic"]
            d4_ham = results[str(c)]["fused_4d"]["ham_val"]
            success = None
            if isic_sum and d4_ham:
                success = {
                    "isic_ge_gated": isic_sum["mean_net_reward"]["mean"] >= gated["mean_net_reward"],
                    "ham_ge_4d_minus_0.01": ham_sum["mean_net_reward"]["mean"] >= d4_ham["mean_net_reward"]["mean"] - 0.01,
                }
                success["pass"] = bool(success["isic_ge_gated"] and success["ham_ge_4d_minus_0.01"])

            results[str(c)]["arms"][arm] = {
                "isic": isic_sum,
                "ham_val": ham_sum,
                "gated_matched": gated,
                "val_meta_req": req,
                "theta": theta,
                "residual_lambda": summ.get("residual_lambda"),
                "success_prereg": success,
            }
            print(f"c={c} arm={arm} success={success}")

    # Figure
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    markers = {"a": "^", "b": "s", "c": "D", "4d": "o"}
    for c in COSTS:
        r = results[str(c)]
        ax.scatter([0], [r["never"]["mean_net_reward"]], marker="x", color="k", s=40)
        if r["fused_4d"]["isic"]:
            for s in r["fused_4d"]["isic"]["mean_net_reward"]["values"]:
                pass
            # plot seed means via values if present
            vals = r["fused_4d"]["isic"]["mean_net_reward"].get("values")
            # approximate cost from mean info if available — use 0 placeholder; better from seeds
        for arm in ARMS:
            block = r["arms"].get(arm)
            if not block or not block["isic"]:
                continue
            # need per-seed costs — re-read not stored; use mean_info from summary mean only once
            # Store wasn't per-seed list of costs in summarize — values for netR only
            net_vals = block["isic"]["mean_net_reward"]["values"]
            # use gated cost as x approx? Better: use metadata_request_rate * c
            meta = block["isic"]["metadata_request_rate"]["mean"]
            xs = [meta * c] * len(net_vals)
            ax.scatter(xs, net_vals, marker=markers[arm], label=f"{arm} c={c}", alpha=0.85, zorder=5)
            g = block["gated_matched"]
            ax.scatter([g["mean_info_cost"]], [g["mean_net_reward"]], marker="+", color="tab:blue", s=60, zorder=4)
        if r["fused_4d"]["isic"]:
            meta4 = r["fused_4d"]["isic"].get("metadata_request_rate", {}).get("mean", 0)
            vals = r["fused_4d"]["isic"]["mean_net_reward"]["values"]
            ax.scatter([meta4 * c] * len(vals), vals, marker=markers["4d"], facecolors="none", edgecolors="gray", label=f"4d c={c}")
    ax.set_xlabel("avg info cost (ISIC)")
    ax.set_ylabel("mean net reward")
    ax.set_title("Phase 4f: shift-robust arms vs 4d fused (ISIC)")
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_path = ROOT / "results/figures/phase4f_netR_vs_cost.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print("Wrote", out / "summary.json", fig_path)


def summarize_extra(rows):
    if not rows:
        return None
    base = summarize_metrics(rows)
    for k in ("mean_net_reward", "mean_table_reward_raw", "metadata_request_rate", "uncertainty_request_rate", "mean_info_cost"):
        if k in base or k not in rows[0]:
            continue
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        base[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0), "values": vals.tolist()}
    return base


@torch.no_grad()
def rollout_metrics_val(q, env, indices, info_cost, device):
    env.info_cost = info_cost
    from src.envs.sequential_diagnosis import ACT_REQUEST_META, ACT_REQUEST_UNC

    table_r, costs, meta_req, unc_req, preds = [], [], [], [], []
    for idx in indices:
        obs, info = env.reset(options={"index": int(idx)})
        label = int(info["label"])
        ep_cost = 0.0
        did_meta = did_unc = False
        pred = None
        done = False
        while not done:
            a = select_action_masked(q, obs, 0.0, env.action_masks(), device)
            obs, r, done, _, _ = env.step(a)
            if a == ACT_REQUEST_META:
                did_meta = True
                ep_cost += info_cost
            elif a == ACT_REQUEST_UNC:
                did_unc = True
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
        unc_req.append(float(did_unc))
    m = dict(evaluate_predictions(env.labels[indices], np.asarray(preds), reward_table=RT))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["mean_info_cost"] = float(np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


if __name__ == "__main__":
    main()
