#!/usr/bin/env python3
"""Phase 4b ISIC per-fold eval for sequential Double DQN vs never/always/matched-gated."""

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
from src.agents.dqn import QNetwork
from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import load_oof_bundle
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
COSTS = [0.0, 0.05, 0.1, 0.25, 2.0]
COST_TAGS = {0.0: "0", 0.05: "0p05", 0.1: "0p1", 0.25: "0p25", 2.0: "2"}


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


def fit_logit(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0))
    clf.fit(X, y)
    return clf


@torch.no_grad()
def agent_rollout_fold(q, probs, labels, meta, ent, mi, info_cost, device):
    env = SequentialDiagnosisEnv(probs, labels, meta, ent, mi, info_cost=info_cost, max_steps=3, seed=0)
    preds, costs, meta_req, unc_req, table_r = [], [], [], [], []
    for i in range(len(labels)):
        obs, info = env.reset(options={"index": i})
        label = int(info["label"])
        ep_cost = 0.0
        did_meta = did_unc = False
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
    preds = np.asarray(preds, dtype=np.int64)
    m = evaluate_predictions(labels, preds, reward_table=reward_table_with_refer(-1.0))
    m = dict(m)
    m["mean_info_cost"] = float(np.mean(costs))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham", source="oof_prior")
    enc = MetadataEncoder.fit(ham.meta)
    Xa = log_probs(ham.probs)
    Xm = enc.transform(ham.meta)
    clf_a = fit_logit(Xa, ham.labels)
    clf_b = fit_logit(np.concatenate([Xa, Xm], axis=1), ham.labels)

    folds = np.load(ROOT / "features/oof_prior/isic_test_folds/folds.npz")
    y = folds["labels"].astype(np.int64)
    ids = folds["image_ids"].astype(str)
    isic = load_oof_bundle("isic_test", source="oof_prior")
    meta_ord = isic.meta.set_index("image_id").loc[ids].reset_index()
    m_isic = enc.transform(meta_ord)
    n_folds = folds["fold_means"].shape[0]
    ent = folds["fold_ents"]
    mi = folds["fold_mis"]

    pa_folds = [clf_a.predict_proba(log_probs(folds["fold_means"][f])) for f in range(n_folds)]
    pb_folds = [
        clf_b.predict_proba(np.concatenate([log_probs(folds["fold_means"][f]), m_isic], axis=1))
        for f in range(n_folds)
    ]
    pred_a = [expected_reward_predict(p, T7) for p in pa_folds]
    pred_b = [expected_reward_predict(p, T7) for p in pb_folds]
    max_er = [(p @ T7.astype(np.float64)).max(axis=1) for p in pa_folds]

    # HAM fused for matching θ to agent request rate
    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    max_er_ham = (fused["probs_a"] @ T7.astype(np.float64)).max(axis=1)
    pred_a_ham = expected_reward_predict(fused["probs_a"], T7)
    pred_b_ham = expected_reward_predict(fused["probs_b"], T7)

    out = ROOT / "results" / "raw" / "phase4b_seq_eval"
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    for c in COSTS:
        tag = COST_TAGS[c]
        rid = f"phase4b_seq_ddqn_c{tag}"
        ckpt = ROOT / "results" / "raw" / rid
        if not ckpt.exists():
            print("missing", rid)
            continue
        # agent val request rate for matched θ
        summ = json.loads((ckpt / "summary.json").read_text()) if (ckpt / "summary.json").exists() else {}
        agent_val_req = float(summ.get("val_metadata_request_rate_mean", 0.0))
        # θ so P(maxER < θ) ≈ agent_val_req on HAM
        theta = float(np.quantile(max_er_ham, agent_val_req)) if agent_val_req > 0 else float(max_er_ham.min() - 1)

        seed_rows = []
        for sd in sorted(ckpt.glob("seed_*")):
            if not (sd / "q_network.pt").exists():
                continue
            # infer obs dim from first fold
            obs_dim = 7 + enc.n_features + 1 + 2 + 1 + 1
            q = QNetwork(obs_dim, 0, N_ACTIONS, 0.05).to(device)
            q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
            fold_metrics = []
            for f in range(n_folds):
                fold_metrics.append(
                    agent_rollout_fold(
                        q,
                        folds["fold_means"][f],
                        y,
                        m_isic,
                        ent[f],
                        mi[f],
                        c,
                        device,
                    )
                )
            # average over folds
            keys = fold_metrics[0].keys()
            avg = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in keys}
            seed_rows.append(avg)

        # baselines on ISIC
        def fold_avg(preds_list, req_rate):
            rows = [evaluate_predictions(y, p, reward_table=T7) for p in preds_list]
            m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if isinstance(rows[0][k], (int, float))}
            m["request_rate"] = req_rate
            m["mean_info_cost"] = c * req_rate
            m["mean_net_reward"] = m["mean_reward"] - m["mean_info_cost"]
            return m

        never = fold_avg(pred_a, 0.0)
        always = fold_avg(pred_b, 1.0)
        gated_preds, reqs = [], []
        for f in range(n_folds):
            req = max_er[f] < theta
            gated_preds.append(np.where(req, pred_b[f], pred_a[f]))
            reqs.append(float(req.mean()))
        gated = fold_avg(gated_preds, float(np.mean(reqs)))

        results[str(c)] = {
            "agent_summary": summarize_metrics(seed_rows) if seed_rows else None,
            "agent_seeds": seed_rows,
            "matched_theta": theta,
            "agent_val_meta_req": agent_val_req,
            "never": never,
            "always": always,
            "gated_matched": gated,
            "sanity_gate": summ.get("sanity_gate"),
        }
        print(f"c={c}: agent netR={results[str(c)]['agent_summary']['mean_net_reward'] if seed_rows else None}")

    # figure
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    # gated curve from phase4a if present
    gated_sum = ROOT / "results/raw/phase4a_gated_isic/summary.json"
    if gated_sum.exists():
        gs = json.loads(gated_sum.read_text())["isic_primary"]
        xs, ys = [], []
        for c in [0.0, 0.05, 0.1, 0.25]:
            r = gs[str(c)]["gated"]
            xs.append(r["mean_info_cost"])
            ys.append(r["mean_net_reward"])
        ax.plot(xs, ys, "--o", color="gray", label="gated (θ from HAM netR)")
    for c, tag in COST_TAGS.items():
        if str(c) not in results or not results[str(c)]["agent_seeds"]:
            continue
        seeds = results[str(c)]["agent_seeds"]
        ax.scatter(
            [s["mean_info_cost"] for s in seeds],
            [s["mean_net_reward"] for s in seeds],
            label=f"DQN c={c}",
            zorder=3,
        )
        g = results[str(c)]["gated_matched"]
        ax.scatter([g["mean_info_cost"]], [g["mean_net_reward"]], marker="x", s=70, color="k")
    ax.set_xlabel("avg info cost (ISIC per-fold)")
    ax.set_ylabel("mean net reward")
    ax.set_title("Phase 4b: sequential DQN vs gated (ISIC)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "phase4b_netR_vs_cost.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print("Wrote", out / "summary.json", fig_path)


if __name__ == "__main__":
    main()
