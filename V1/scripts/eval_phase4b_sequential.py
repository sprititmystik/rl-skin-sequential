#!/usr/bin/env python3
"""Phase 4b ISIC per-fold eval: sequential DDQN vs never/always/matched-rate gated.

θ chosen on HAM fused max-E[R] so P(request)≈agent's HAM-val metadata request rate.
Reports mean±SD over seeds, lesion bootstrap CIs (fold-avg), paired tests vs gated.
"""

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
    "mean_reward",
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
def agent_rollout_arrays(q, probs, labels, meta, ent, mi, info_cost, device):
    env = SequentialDiagnosisEnv(probs, labels, meta, ent, mi, info_cost=info_cost, max_steps=3, seed=0)
    n = len(labels)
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
    m = evaluate_predictions(labels, preds, reward_table=RT)
    m = dict(m)
    m["mean_info_cost"] = float(np.mean(costs))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def fold_avg_from_arrays(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds, idx=None):
    rows = []
    for pf, cf, mf, uf, tf in zip(pred_folds, cost_folds, meta_folds, unc_folds, table_folds):
        if idx is None:
            rows.append(metrics_from_arrays(y, pf, cf, mf, uf, tf))
        else:
            rows.append(metrics_from_arrays(y[idx], pf[idx], cf[idx], mf[idx], uf[idx], tf[idx]))
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, np.floating, np.integer))]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def bootstrap_fold_avg(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds, n_boot=N_BOOT, seed=BOOT_SEED):
    point = fold_avg_from_arrays(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds)
    n = len(y)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in REPORT_KEYS if k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        row = fold_avg_from_arrays(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds, idx=idx)
        for k in boots:
            boots[k].append(row[k])
    out = {}
    for k, vals in boots.items():
        arr = np.asarray(vals, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        out[k] = {
            "estimate": point[k],
            "ci_low": float(np.quantile(finite, 0.025)) if len(finite) else float("nan"),
            "ci_high": float(np.quantile(finite, 0.975)) if len(finite) else float("nan"),
        }
    return out


def paired_vs_gated(
    y,
    agent_preds,
    agent_costs,
    agent_meta,
    agent_unc,
    agent_table,
    gated_preds,
    gated_req,  # bool (F, N) or list
    c,
    n_boot=N_BOOT,
    seed=BOOT_SEED,
):
    """Paired bootstrap on fold-avg net R (and key metrics) agent − gated."""
    n_folds = len(agent_preds)
    gated_costs = [gated_req[f].astype(np.float64) * c for f in range(n_folds)]
    gated_meta = [gated_req[f].astype(np.float64) for f in range(n_folds)]
    gated_unc = [np.zeros(len(y), dtype=np.float64) for _ in range(n_folds)]
    gated_table = []
    for f in range(n_folds):
        tr = np.array([float(T7[int(yi), int(pi)]) for yi, pi in zip(y, gated_preds[f])], dtype=np.float64)
        gated_table.append(tr)

    def delta(idx=None):
        a = fold_avg_from_arrays(y, agent_preds, agent_costs, agent_meta, agent_unc, agent_table, idx=idx)
        g = fold_avg_from_arrays(y, gated_preds, gated_costs, gated_meta, gated_unc, gated_table, idx=idx)
        return {k: a[k] - g[k] for k in REPORT_KEYS if k in a and k in g}

    point = delta()
    n = len(y)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d = delta(idx)
        for k in boots:
            boots[k].append(d[k])
    out = {}
    for k, vals in boots.items():
        arr = np.asarray(vals, dtype=np.float64)
        est = point[k]
        if est == 0:
            p = 1.0
        else:
            p = float(min(1.0, np.mean(arr * np.sign(est) <= 0) * 2.0))
        out[k] = {
            "diff_estimate": est,
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "p_value": p,
        }
    return out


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

    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    max_er_ham = (fused["probs_a"] @ T7.astype(np.float64)).max(axis=1)

    out = ROOT / "results" / "raw" / "phase4b_seq_eval"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    obs_dim = 7 + enc.n_features + 1 + 2 + 1 + 1

    for c in COSTS:
        tag = COST_TAGS[c]
        rid = f"phase4b_seq_ddqn_c{tag}"
        ckpt = ROOT / "results" / "raw" / rid
        if not ckpt.exists():
            print("missing", rid)
            continue
        summ = json.loads((ckpt / "summary.json").read_text()) if (ckpt / "summary.json").exists() else {}
        agent_val_req = float(summ.get("val_metadata_request_rate_mean", 0.0))
        if agent_val_req <= 0:
            theta = float(max_er_ham.min() - 1)
        elif agent_val_req >= 1:
            theta = float(max_er_ham.max() + 1)
        else:
            theta = float(np.quantile(max_er_ham, agent_val_req))

        seed_rows = []
        seed_boot = []
        seed_paired = []
        gated_req_folds = [max_er[f] < theta for f in range(n_folds)]
        gated_preds = [np.where(gated_req_folds[f], pred_b[f], pred_a[f]) for f in range(n_folds)]

        for sd in sorted(ckpt.glob("seed_*")):
            if not (sd / "q_network.pt").exists():
                continue
            q = QNetwork(obs_dim, 0, N_ACTIONS, 0.05).to(device)
            q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
            q.eval()
            pred_folds, cost_folds, meta_folds, unc_folds, table_folds = [], [], [], [], []
            for f in range(n_folds):
                preds, costs, meta_r, unc_r, table_r = agent_rollout_arrays(
                    q, folds["fold_means"][f], y, m_isic, ent[f], mi[f], c, device
                )
                pred_folds.append(preds)
                cost_folds.append(costs)
                meta_folds.append(meta_r)
                unc_folds.append(unc_r)
                table_folds.append(table_r)
            avg = fold_avg_from_arrays(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds)
            seed_rows.append(avg)
            seed_boot.append(
                bootstrap_fold_avg(y, pred_folds, cost_folds, meta_folds, unc_folds, table_folds, seed=BOOT_SEED + int(sd.name.split("_")[1]))
            )
            seed_paired.append(
                paired_vs_gated(
                    y,
                    pred_folds,
                    cost_folds,
                    meta_folds,
                    unc_folds,
                    table_folds,
                    gated_preds,
                    gated_req_folds,
                    c,
                    seed=BOOT_SEED + 100 + int(sd.name.split("_")[1]),
                )
            )
            print(
                f"c={c} {sd.name}: netR={avg['mean_net_reward']:.3f} "
                f"meta={avg['metadata_request_rate']:.3f} unc={avg['uncertainty_request_rate']:.3f}"
            )

        never = baseline_pack(y, pred_a, 0.0, c)
        always = baseline_pack(y, pred_b, 1.0, c)
        gated = baseline_pack(y, gated_preds, float(np.mean([r.mean() for r in gated_req_folds])), c)

        # median p across seeds for paired netR
        paired_summary = None
        if seed_paired:
            paired_summary = {}
            for k in seed_paired[0]:
                ps = [r[k]["p_value"] for r in seed_paired]
                diffs = [r[k]["diff_estimate"] for r in seed_paired]
                paired_summary[k] = {
                    "median_p": float(np.median(ps)),
                    "mean_diff": float(np.mean(diffs)),
                    "per_seed_p": ps,
                    "per_seed_diff": diffs,
                }

        results[str(c)] = {
            "agent_summary": summarize_extra(seed_rows) if seed_rows else None,
            "agent_seeds": seed_rows,
            "agent_seed_bootstrap": seed_boot,
            "paired_vs_gated": paired_summary,
            "paired_vs_gated_per_seed": seed_paired,
            "matched_theta": theta,
            "agent_val_meta_req": agent_val_req,
            "never": never,
            "always": always,
            "gated_matched": gated,
            "sanity_gate": summ.get("sanity_gate"),
            "n_seeds": len(seed_rows),
        }
        if seed_rows:
            s = results[str(c)]["agent_summary"]
            print(
                f"c={c} SUMMARY netR={s['mean_net_reward']['mean']:.3f}±{s['mean_net_reward']['std']:.3f} "
                f"unc={s['uncertainty_request_rate']['mean']:.3f} "
                f"vs gated Δ={paired_summary['mean_net_reward']['mean_diff']:.3f} "
                f"med_p={paired_summary['mean_net_reward']['median_p']:.3g}"
            )

    # Figure: ISIC net R vs avg info cost
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    gated_sum = ROOT / "results/raw/phase4a_gated_isic/summary.json"
    if gated_sum.exists():
        gs = json.loads(gated_sum.read_text())["isic_primary"]
        xs, ys = [], []
        for c in [0.0, 0.05, 0.1, 0.25]:
            r = gs[str(c)]["gated"]
            xs.append(r["mean_info_cost"])
            ys.append(r["mean_net_reward"])
        ax.plot(xs, ys, "--o", color="gray", label="gated (θ max HAM netR)", zorder=2)
        # never / always at a representative cost scale
        nev = gs["0.0"]["never"]
        ax.scatter([0.0], [nev["mean_net_reward"]], marker="s", s=70, color="k", label="never", zorder=4)
        # always: netR = table_R_always - c; show for each c in curve
        al0 = gs["0.0"]["always"]["mean_reward"] if "mean_reward" in gs["0.0"]["always"] else gs["0.0"]["always"]["mean_net_reward"]
        # prefer storing mean_net at each c from our results
    for c in COSTS:
        key = str(c)
        if key not in results:
            continue
        r = results[key]
        ax.scatter(
            [r["never"]["mean_info_cost"]],
            [r["never"]["mean_net_reward"]],
            marker="s",
            s=40,
            color="k",
            zorder=3,
        )
        ax.scatter(
            [r["always"]["mean_info_cost"]],
            [r["always"]["mean_net_reward"]],
            marker="x",
            s=60,
            color="tab:red",
            zorder=3,
        )
        if r["agent_seeds"]:
            seeds = r["agent_seeds"]
            ax.scatter(
                [s["mean_info_cost"] for s in seeds],
                [s["mean_net_reward"] for s in seeds],
                label=f"DDQN c={c}",
                zorder=5,
                alpha=0.85,
            )
            g = r["gated_matched"]
            ax.scatter(
                [g["mean_info_cost"]],
                [g["mean_net_reward"]],
                marker="D",
                s=55,
                facecolors="none",
                edgecolors="tab:blue",
                zorder=4,
            )
    # dedupe legend: mark always once
    ax.scatter([], [], marker="x", s=60, color="tab:red", label="always")
    ax.scatter([], [], marker="D", s=55, facecolors="none", edgecolors="tab:blue", label="gated (matched rate)")
    ax.set_xlabel("avg info cost (ISIC per-fold)")
    ax.set_ylabel("mean net reward")
    ax.set_title("Phase 4b: sequential DDQN vs baselines (ISIC)")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "phase4b_netR_vs_cost.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(results, indent=2))
    # concise table for notes
    table = []
    for c in COSTS:
        key = str(c)
        if key not in results or not results[key]["agent_seeds"]:
            continue
        s = results[key]["agent_summary"]
        p = results[key]["paired_vs_gated"]
        table.append(
            {
                "c": c,
                "net_R": f"{s['mean_net_reward']['mean']:.3f}±{s['mean_net_reward']['std']:.3f}",
                "table_R": f"{s['mean_table_reward_raw']['mean']:.3f}±{s['mean_table_reward_raw']['std']:.3f}",
                "mel": f"{s['mel_sensitivity']['mean']:.3f}±{s['mel_sensitivity']['std']:.3f}",
                "bcc": f"{s['bcc_sensitivity']['mean']:.3f}±{s['bcc_sensitivity']['std']:.3f}",
                "mism": f"{s['malignant_mismanagement']['mean']:.3f}±{s['malignant_mismanagement']['std']:.3f}",
                "bfa": f"{s['benign_false_alarm']['mean']:.3f}±{s['benign_false_alarm']['std']:.3f}",
                "meta_req": f"{s['metadata_request_rate']['mean']:.3f}±{s['metadata_request_rate']['std']:.3f}",
                "unc_req": f"{s['uncertainty_request_rate']['mean']:.3f}±{s['uncertainty_request_rate']['std']:.3f}",
                "refer": f"{s['refer_rate']['mean']:.3f}±{s['refer_rate']['std']:.3f}",
                "gated_netR": results[key]["gated_matched"]["mean_net_reward"],
                "never_netR": results[key]["never"]["mean_net_reward"],
                "always_netR": results[key]["always"]["mean_net_reward"],
                "vs_gated_dNetR": p["mean_net_reward"]["mean_diff"],
                "vs_gated_med_p": p["mean_net_reward"]["median_p"],
            }
        )
    (out / "table.json").write_text(json.dumps(table, indent=2))
    print("Wrote", out / "summary.json", out / "table.json", fig_path)


if __name__ == "__main__":
    main()
