#!/usr/bin/env python3
"""Phase 4d ISIC per-fold: fused-state DDQN vs raw-meta DDQN vs rate-matched gated / never / always."""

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
RT = reward_table_with_refer(-1.0)
COSTS = [0.0, 0.05, 0.1, 0.25, 2.0]
COST_TAGS = {0.0: "0", 0.05: "0p05", 0.1: "0p1", 0.25: "0p25", 2.0: "2"}
N_BOOT = 2000
BOOT_SEED = 0
REPORT_KEYS = [
    "mean_net_reward",
    "mean_table_reward_raw",
    "mel_sensitivity",
    "bcc_sensitivity",
    "malignant_mismanagement",
    "benign_false_alarm",
    "metadata_request_rate",
    "uncertainty_request_rate",
    "refer_rate",
    "mean_info_cost",
]


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


def fit_logit(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0))
    clf.fit(X, y)
    return clf


@torch.no_grad()
def agent_rollout_arrays(q, env, info_cost, device):
    n = env.n
    preds = np.empty(n, dtype=np.int64)
    costs = np.zeros(n, dtype=np.float64)
    meta_req = np.zeros(n, dtype=np.float64)
    unc_req = np.zeros(n, dtype=np.float64)
    table_r = np.zeros(n, dtype=np.float64)
    for i in range(n):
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
        preds[i] = pred
        table_r[i] = float(env.refer_reward if pred == 7 else T7[label, pred])
        costs[i] = ep_cost
        meta_req[i] = float(did_meta)
        unc_req[i] = float(did_unc)
    return preds, costs, meta_req, unc_req, table_r


def metrics_from_arrays(labels, preds, costs, meta_req, unc_req, table_r):
    m = dict(evaluate_predictions(labels, preds, reward_table=RT))
    m["mean_info_cost"] = float(np.mean(costs))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def fold_avg(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds, idx=None):
    rows = []
    for pf, cf, mf, uf, tf in zip(pred_folds, cost_folds, meta_folds, unc_folds, table_folds):
        if idx is None:
            rows.append(metrics_from_arrays(y, pf, cf, mf, uf, tf))
        else:
            rows.append(metrics_from_arrays(y[idx], pf[idx], cf[idx], mf[idx], uf[idx], tf[idx]))
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, np.floating, np.integer))]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def paired_netr(y, a_preds, a_costs, a_meta, a_unc, a_table, b_preds, b_costs, b_meta, b_unc, b_table, n_boot=N_BOOT, seed=0):
    def delta(idx=None):
        a = fold_avg(y, a_preds, a_costs, a_meta, a_unc, a_table, idx=idx)
        b = fold_avg(y, b_preds, b_costs, b_meta, b_unc, b_table, idx=idx)
        return a["mean_net_reward"] - b["mean_net_reward"]

    point = delta()
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = delta(rng.integers(0, n, size=n))
    if point == 0:
        p = 1.0
    else:
        p = float(min(1.0, np.mean(diffs * np.sign(point) <= 0) * 2.0))
    return {
        "diff_estimate": float(point),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_value": p,
    }


def summarize_extra(seed_rows):
    base = summarize_metrics(seed_rows)
    for k in REPORT_KEYS:
        if k in base or k not in seed_rows[0]:
            continue
        vals = np.array([r[k] for r in seed_rows], dtype=np.float64)
        base[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
            "values": vals.tolist(),
        }
    return base


def baseline_pack(y, pred_folds, req_rate, c):
    rows = [evaluate_predictions(y, p, reward_table=T7) for p in pred_folds]
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, np.floating, np.integer))]
    m = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    m["request_rate"] = float(req_rate)
    m["mean_info_cost"] = float(c * req_rate)
    m["mean_net_reward"] = float(m["mean_reward"] - m["mean_info_cost"])
    m["metadata_request_rate"] = float(req_rate)
    m["uncertainty_request_rate"] = 0.0
    m["mean_table_reward_raw"] = float(m["mean_reward"])
    return m


def eval_raw_agent(ckpt, cnn_folds, y, m_isic, ent, mi, c, enc_n, device):
    obs_dim = 7 + enc_n + 1 + 2 + 1 + 1
    seed_rows, paired_store = [], []
    n_folds = cnn_folds.shape[0]
    for sd in sorted(ckpt.glob("seed_*")):
        if not (sd / "q_network.pt").exists():
            continue
        q = QNetwork(obs_dim, 0, N_ACTIONS, 0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        pred_folds, cost_folds, meta_folds, unc_folds, table_folds = [], [], [], [], []
        for f in range(n_folds):
            env = SequentialDiagnosisEnv(
                cnn_folds[f],
                y,
                m_isic,
                ent[f],
                mi[f],
                info_cost=c,
                max_steps=3,
                seed=0,
                state_mode="raw_meta",
            )
            preds, costs, meta_r, unc_r, table_r = agent_rollout_arrays(q, env, c, device)
            pred_folds.append(preds)
            cost_folds.append(costs)
            meta_folds.append(meta_r)
            unc_folds.append(unc_r)
            table_folds.append(table_r)
        avg = fold_avg(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds)
        seed_rows.append(avg)
        paired_store.append((pred_folds, cost_folds, meta_folds, unc_folds, table_folds))
        print(f"  raw {sd.name}: netR={avg['mean_net_reward']:.3f} meta={avg['metadata_request_rate']:.3f} unc={avg['uncertainty_request_rate']:.3f}")
    return seed_rows, paired_store


def eval_fused_agent(ckpt, pa_folds, pb_folds, y, ent, mi, c, device):
    obs_dim = 12
    seed_rows, paired_store = [], []
    n_folds = len(pa_folds)
    for sd in sorted(ckpt.glob("seed_*")):
        if not (sd / "q_network.pt").exists():
            continue
        q = QNetwork(obs_dim, 0, N_ACTIONS, 0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        pred_folds, cost_folds, meta_folds, unc_folds, table_folds = [], [], [], [], []
        for f in range(n_folds):
            env = SequentialDiagnosisEnv(
                pa_folds[f],
                y,
                np.zeros((len(y), 0), dtype=np.float32),
                ent[f],
                mi[f],
                info_cost=c,
                max_steps=3,
                seed=0,
                state_mode="fused",
                probs_b=pb_folds[f],
            )
            preds, costs, meta_r, unc_r, table_r = agent_rollout_arrays(q, env, c, device)
            pred_folds.append(preds)
            cost_folds.append(costs)
            meta_folds.append(meta_r)
            unc_folds.append(unc_r)
            table_folds.append(table_r)
        avg = fold_avg(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds)
        seed_rows.append(avg)
        paired_store.append((pred_folds, cost_folds, meta_folds, unc_folds, table_folds))
        print(f"  fused {sd.name}: netR={avg['mean_net_reward']:.3f} meta={avg['metadata_request_rate']:.3f} unc={avg['uncertainty_request_rate']:.3f}")
    return seed_rows, paired_store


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
    cnn_folds = folds["fold_means"]

    pa_folds = [clf_a.predict_proba(log_probs(cnn_folds[f])).astype(np.float32) for f in range(n_folds)]
    pb_folds = [
        clf_b.predict_proba(np.concatenate([log_probs(cnn_folds[f]), m_isic], axis=1)).astype(np.float32)
        for f in range(n_folds)
    ]
    pred_a = [expected_reward_predict(p, T7) for p in pa_folds]
    pred_b = [expected_reward_predict(p, T7) for p in pb_folds]
    max_er = [(p @ T7.astype(np.float64)).max(axis=1) for p in pa_folds]

    fused_ham = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    max_er_ham = (fused_ham["probs_a"] @ T7.astype(np.float64)).max(axis=1)

    out = ROOT / "results" / "raw" / "phase4d_isic_eval"
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    for c in COSTS:
        tag = COST_TAGS[c]
        raw_ckpt = ROOT / "results" / "raw" / f"phase4b_seq_ddqn_c{tag}"
        fused_ckpt = ROOT / "results" / "raw" / f"phase4d_fused_ddqn_c{tag}"
        print(f"\n=== c={c} ===")

        # rate-match θ to fused agent if available else raw
        req_target = 0.0
        for ck in (fused_ckpt, raw_ckpt):
            if (ck / "summary.json").exists():
                req_target = float(json.loads((ck / "summary.json").read_text()).get("val_metadata_request_rate_mean", 0.0))
                break
        # Prefer fused's own rate when present for gated matched to fused; also compute raw-matched gated
        raw_req = (
            float(json.loads((raw_ckpt / "summary.json").read_text())["val_metadata_request_rate_mean"])
            if (raw_ckpt / "summary.json").exists()
            else 0.0
        )
        fused_req = (
            float(json.loads((fused_ckpt / "summary.json").read_text())["val_metadata_request_rate_mean"])
            if (fused_ckpt / "summary.json").exists()
            else None
        )

        def theta_for(rate):
            if rate is None or rate <= 0:
                return float(max_er_ham.min() - 1)
            if rate >= 1:
                return float(max_er_ham.max() + 1)
            return float(np.quantile(max_er_ham, rate))

        theta_raw = theta_for(raw_req)
        theta_fused = theta_for(fused_req if fused_req is not None else raw_req)

        never = baseline_pack(y, pred_a, 0.0, c)
        always = baseline_pack(y, pred_b, 1.0, c)

        def gated_at(theta):
            reqs = [max_er[f] < theta for f in range(n_folds)]
            preds = [np.where(reqs[f], pred_b[f], pred_a[f]) for f in range(n_folds)]
            pack = baseline_pack(y, preds, float(np.mean([r.mean() for r in reqs])), c)
            # arrays for paired: zero unc, costs = c * req
            cost_folds = [reqs[f].astype(np.float64) * c for f in range(n_folds)]
            meta_folds = [reqs[f].astype(np.float64) for f in range(n_folds)]
            unc_folds = [np.zeros(len(y)) for _ in range(n_folds)]
            table_folds = [
                np.array([float(T7[int(yi), int(pi)]) for yi, pi in zip(y, preds[f])]) for f in range(n_folds)
            ]
            return pack, preds, cost_folds, meta_folds, unc_folds, table_folds

        gated_raw_pack, *gated_raw_arr = gated_at(theta_raw)
        gated_fused_pack, *gated_fused_arr = gated_at(theta_fused)

        raw_rows, raw_store = ([], [])
        if raw_ckpt.exists():
            raw_rows, raw_store = eval_raw_agent(raw_ckpt, cnn_folds, y, m_isic, ent, mi, c, enc.n_features, device)

        fused_rows, fused_store = ([], [])
        if fused_ckpt.exists() and (fused_ckpt / "summary.json").exists():
            # only eval if at least one seed finished
            if any((sd / "q_network.pt").exists() for sd in fused_ckpt.glob("seed_*")):
                fused_rows, fused_store = eval_fused_agent(fused_ckpt, pa_folds, pb_folds, y, ent, mi, c, device)

        # paired: each seed vs its rate-matched gated
        raw_paired, fused_paired = [], []
        for s, store in enumerate(raw_store):
            raw_paired.append(paired_netr(y, *store, *gated_raw_arr, seed=BOOT_SEED + s))
        for s, store in enumerate(fused_store):
            fused_paired.append(paired_netr(y, *store, *gated_fused_arr, seed=BOOT_SEED + 50 + s))

        def paired_sum(ps):
            if not ps:
                return None
            return {
                "mean_diff": float(np.mean([p["diff_estimate"] for p in ps])),
                "median_p": float(np.median([p["p_value"] for p in ps])),
                "per_seed": ps,
            }

        results[str(c)] = {
            "raw": {
                "summary": summarize_extra(raw_rows) if raw_rows else None,
                "seeds": raw_rows,
                "val_meta_req": raw_req,
                "paired_vs_gated": paired_sum(raw_paired),
            },
            "fused": {
                "summary": summarize_extra(fused_rows) if fused_rows else None,
                "seeds": fused_rows,
                "val_meta_req": fused_req,
                "paired_vs_gated": paired_sum(fused_paired),
            },
            "never": never,
            "always": always,
            "gated_matched_raw": gated_raw_pack,
            "gated_matched_fused": gated_fused_pack,
            "theta_raw": theta_raw,
            "theta_fused": theta_fused,
        }
        rs = results[str(c)]["raw"]["summary"]
        fs = results[str(c)]["fused"]["summary"]
        raw_s = "n/a" if not rs else f"{rs['mean_net_reward']['mean']:.3f}"
        fus_s = "n/a" if not fs else f"{fs['mean_net_reward']['mean']:.3f}"
        print(
            f"c={c} raw netR={raw_s} fused={fus_s} "
            f"gated_f={gated_fused_pack['mean_net_reward']:.3f} never={never['mean_net_reward']:.3f}"
        )

    # Figure
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    gated_sum = ROOT / "results/raw/phase4a_gated_isic/summary.json"
    if gated_sum.exists():
        gs = json.loads(gated_sum.read_text())["isic_primary"]
        xs, ys = [], []
        for c in [0.0, 0.05, 0.1, 0.25]:
            r = gs[str(c)]["gated"]
            xs.append(r["mean_info_cost"])
            ys.append(r["mean_net_reward"])
        ax.plot(xs, ys, "--o", color="gray", label="gated (θ max HAM netR)", zorder=2)

    for c in COSTS:
        r = results[str(c)]
        ax.scatter([r["never"]["mean_info_cost"]], [r["never"]["mean_net_reward"]], marker="s", s=40, color="k", zorder=3)
        ax.scatter([r["always"]["mean_info_cost"]], [r["always"]["mean_net_reward"]], marker="x", s=55, color="tab:red", zorder=3)
        if r["raw"]["seeds"]:
            ax.scatter(
                [s["mean_info_cost"] for s in r["raw"]["seeds"]],
                [s["mean_net_reward"] for s in r["raw"]["seeds"]],
                marker="o",
                alpha=0.85,
                label=f"raw DDQN c={c}",
                zorder=5,
            )
        if r["fused"]["seeds"]:
            ax.scatter(
                [s["mean_info_cost"] for s in r["fused"]["seeds"]],
                [s["mean_net_reward"] for s in r["fused"]["seeds"]],
                marker="^",
                alpha=0.85,
                label=f"fused DDQN c={c}",
                zorder=5,
            )
        g = r["gated_matched_fused"]
        ax.scatter([g["mean_info_cost"]], [g["mean_net_reward"]], marker="D", s=50, facecolors="none", edgecolors="tab:blue", zorder=4)

    ax.scatter([], [], marker="s", s=40, color="k", label="never")
    ax.scatter([], [], marker="x", s=55, color="tab:red", label="always")
    ax.scatter([], [], marker="D", s=50, facecolors="none", edgecolors="tab:blue", label="gated (matched)")
    ax.set_xlabel("avg info cost (ISIC per-fold)")
    ax.set_ylabel("mean net reward")
    ax.set_title("Phase 4d: fused vs raw sequential DDQN (ISIC)")
    ax.legend(fontsize=6.5, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "phase4d_netR_vs_cost.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print("Wrote", out / "summary.json", fig_path)


if __name__ == "__main__":
    main()
