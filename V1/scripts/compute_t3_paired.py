#!/usr/bin/env python3
"""Phase 5: paired bootstrap tests for T3 (c=0.05; no training).

(a) 4f-C ensemble vs gated — lesion bootstrap on fold-avg net R & mism
(b) gated vs never — lesion bootstrap on fold-avg mism
(c) 4f-C (n=5) vs fused DDQN (n=5) — paired seed bootstrap on net R & mism

Writes results/raw/phase5_t3_paired.json.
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

from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import load_oof_bundle
from src.data.metadata_features import MetadataEncoder
from src.envs.sequential_diagnosis import (
    ACT_REFER,
    ACT_REQUEST_META,
    ACT_REQUEST_UNC,
    N_DIAG,
    SequentialDiagnosisEnv,
)
from src.evaluation.metrics import malignant_mismanagement_rate
from src.rewards import DIAGNOSIS_REWARD_TABLE

# Reuse ensemble helpers from Idea B eval (same frozen 4f-C checkpoints).
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase6_idea_b_ensemble import ensemble_action, load_4fc_nets  # noqa: E402

T7 = DIAGNOSIS_REWARD_TABLE
N_BOOT = 2000
C = 0.05


def fit_logit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0)).fit(X, y)


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


@torch.no_grad()
def rollout_arrays(nets, env, indices, info_cost, method, device):
    n = len(indices)
    preds = np.empty(n, dtype=np.int64)
    costs = np.zeros(n, dtype=np.float64)
    table_r = np.zeros(n, dtype=np.float64)
    for j, idx in enumerate(indices):
        obs, info = env.reset(options={"index": int(idx)})
        label = int(info["label"])
        ep_cost = 0.0
        pred = None
        done = False
        while not done:
            a = ensemble_action(nets, obs, env.action_masks(), method, device)
            obs, _, done, _, _ = env.step(a)
            if a == ACT_REQUEST_META or a == ACT_REQUEST_UNC:
                ep_cost += info_cost
            elif a == ACT_REFER:
                pred = 7
            elif a < N_DIAG:
                pred = a
        if pred is None:
            pred = 7
        preds[j] = pred
        table_r[j] = float(env.refer_reward if pred == 7 else T7[label, pred])
        costs[j] = ep_cost
    return preds, costs, table_r


def fold_avg_metrics(y, pred_folds, cost_folds, table_folds, idx=None):
    """Average metrics across folds (optionally on lesion subset idx)."""
    rows = []
    for f in range(len(pred_folds)):
        if idx is None:
            yy, pp, cc, tt = y, pred_folds[f], cost_folds[f], table_folds[f]
        else:
            yy, pp, cc, tt = y[idx], pred_folds[f][idx], cost_folds[f][idx], table_folds[f][idx]
        rows.append(
            {
                "mean_net_reward": float(np.mean(tt) - np.mean(cc)),
                "malignant_mismanagement": malignant_mismanagement_rate(yy, pp),
            }
        )
    return {
        "mean_net_reward": float(np.mean([r["mean_net_reward"] for r in rows])),
        "malignant_mismanagement": float(np.mean([r["malignant_mismanagement"] for r in rows])),
    }


def paired_lesion_bootstrap(y, a_preds, a_costs, a_table, b_preds, b_costs, b_table, keys, n_boot=N_BOOT, seed=0):
    """Paired bootstrap of (a − b) on fold-averaged metrics."""
    point_a = fold_avg_metrics(y, a_preds, a_costs, a_table)
    point_b = fold_avg_metrics(y, b_preds, b_costs, b_table)
    point = {k: point_a[k] - point_b[k] for k in keys}
    n = len(y)
    rng = np.random.default_rng(seed)
    boots = {k: np.empty(n_boot) for k in keys}
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aa = fold_avg_metrics(y, a_preds, a_costs, a_table, idx=idx)
        bb = fold_avg_metrics(y, b_preds, b_costs, b_table, idx=idx)
        for k in keys:
            boots[k][i] = aa[k] - bb[k]
    out = {}
    for k in keys:
        est = point[k]
        arr = boots[k]
        if est == 0:
            p = 1.0
        else:
            p = float(min(1.0, np.mean(arr * np.sign(est) <= 0) * 2.0))
        out[k] = {
            "diff_estimate": float(est),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "p_value": p,
            "n_boot": n_boot,
            "a_point": float(point_a[k]),
            "b_point": float(point_b[k]),
        }
    return out


def paired_seed_bootstrap(a_vals, b_vals, n_boot=N_BOOT, seed=0):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
    diffs = a - b
    point = float(diffs.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(diffs), size=len(diffs))
        boots[i] = float(diffs[idx].mean())
    if point == 0:
        p = 1.0
    else:
        p = float(min(1.0, np.mean(boots * np.sign(point) <= 0) * 2.0))
    return {
        "diff_estimate": point,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
        "p_value": p,
        "n_boot": n_boot,
        "n_seeds": int(len(diffs)),
        "a_mean": float(a.mean()),
        "b_mean": float(b.mean()),
        "per_seed_diff": [float(x) for x in diffs],
    }


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    f_eval = json.loads((ROOT / "results/raw/phase4f_eval/summary.json").read_text())
    d_eval = json.loads((ROOT / "results/raw/phase4d_isic_eval/summary.json").read_text())
    b_ens = json.loads((ROOT / "results/raw/phase6_idea_b_ensemble/summary.json").read_text())
    method = b_ens["phase4f_c_c0p05"]["ham_val"]["chosen_method"]
    theta = float(f_eval["0.05"]["arms"]["c"]["theta"])
    print(f"device={device} ensemble_method={method} gated_theta={theta:.6f}")

    ham = load_oof_bundle("ham", source="oof_prior")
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
    pa = [clf_a.predict_proba(log_probs(folds["fold_means"][f])).astype(np.float32) for f in range(n_folds)]
    pb = [
        clf_b.predict_proba(np.concatenate([log_probs(folds["fold_means"][f]), m_isic], 1)).astype(np.float32)
        for f in range(n_folds)
    ]
    max_er = [(p @ T7.astype(np.float64)).max(1) for p in pa]
    pred_never = [expected_reward_predict(p, T7) for p in pa]
    pred_meta = [expected_reward_predict(p, T7) for p in pb]
    pred_gated = [np.where(max_er[f] < theta, pred_meta[f], pred_never[f]) for f in range(n_folds)]
    req_gated = [(max_er[f] < theta).astype(np.float64) for f in range(n_folds)]

    zero_cost = [np.zeros(len(y)) for _ in range(n_folds)]
    never_table = [np.array([float(T7[int(yi), int(pi)]) for yi, pi in zip(y, pred_never[f])]) for f in range(n_folds)]
    gated_table = [np.array([float(T7[int(yi), int(pi)]) for yi, pi in zip(y, pred_gated[f])]) for f in range(n_folds)]
    gated_cost = [req_gated[f] * C for f in range(n_folds)]

    print("Rolling out 4f-C ensemble on ISIC folds…")
    nets = load_4fc_nets(device)
    assert len(nets) == 5, len(nets)
    ens_preds, ens_costs, ens_table = [], [], []
    for f in range(n_folds):
        env = SequentialDiagnosisEnv(
            pa[f],
            y,
            np.zeros((len(y), 0), np.float32),
            ent[f],
            mi[f],
            info_cost=C,
            max_steps=3,
            seed=0,
            state_mode="fused",
            probs_b=pb[f],
        )
        preds, costs, table_r = rollout_arrays(nets, env, np.arange(len(y)), C, method, device)
        ens_preds.append(preds)
        ens_costs.append(costs)
        ens_table.append(table_r)
        print(f"  fold {f}: netR={np.mean(table_r)-np.mean(costs):.4f} mism={malignant_mismanagement_rate(y, preds):.4f}")

    # (a) ensemble − gated
    a = paired_lesion_bootstrap(
        y, ens_preds, ens_costs, ens_table, pred_gated, gated_cost, gated_table,
        keys=["mean_net_reward", "malignant_mismanagement"], seed=501,
    )
    print("\n(a) ensemble − gated")
    for k, v in a.items():
        print(f"  {k}: Δ={v['diff_estimate']:+.4f} CI=[{v['ci_low']:+.4f},{v['ci_high']:+.4f}] p={v['p_value']:.4g}")

    # (b) gated − never (mism only; also report net R for completeness)
    b = paired_lesion_bootstrap(
        y, pred_gated, gated_cost, gated_table, pred_never, zero_cost, never_table,
        keys=["malignant_mismanagement", "mean_net_reward"], seed=502,
    )
    print("\n(b) gated − never")
    for k, v in b.items():
        print(f"  {k}: Δ={v['diff_estimate']:+.4f} CI=[{v['ci_low']:+.4f},{v['ci_high']:+.4f}] p={v['p_value']:.4g}")

    # (c) 4f-C − fused, seed-paired
    f4c_R = f_eval["0.05"]["arms"]["c"]["isic"]["mean_net_reward"]["values"]
    f4c_m = f_eval["0.05"]["arms"]["c"]["isic"]["malignant_mismanagement"]["values"]
    fus_R = d_eval["0.05"]["fused"]["summary"]["mean_net_reward"]["values"]
    fus_m = d_eval["0.05"]["fused"]["summary"]["malignant_mismanagement"]["values"]
    assert len(f4c_R) == 5 and len(fus_R) == 5
    c_net = paired_seed_bootstrap(f4c_R, fus_R, seed=503)
    c_mism = paired_seed_bootstrap(f4c_m, fus_m, seed=504)
    print("\n(c) 4f-C − fused (seed-paired n=5)")
    print(f"  netR: Δ={c_net['diff_estimate']:+.4f} CI=[{c_net['ci_low']:+.4f},{c_net['ci_high']:+.4f}] p={c_net['p_value']:.4g}")
    print(f"  mism: Δ={c_mism['diff_estimate']:+.4f} CI=[{c_mism['ci_low']:+.4f},{c_mism['ci_high']:+.4f}] p={c_mism['p_value']:.4g}")

    out = {
        "c": C,
        "n_boot": N_BOOT,
        "ensemble_method": method,
        "gated_theta": theta,
        "a_ensemble_minus_gated": a,
        "b_gated_minus_never": {
            "malignant_mismanagement": b["malignant_mismanagement"],
            "mean_net_reward": b["mean_net_reward"],
        },
        "c_4fc_minus_fused_seed": {
            "mean_net_reward": c_net,
            "malignant_mismanagement": c_mism,
        },
    }
    path = ROOT / "results/raw/phase5_t3_paired.json"
    path.write_text(json.dumps(out, indent=2))
    print("Wrote", path)


if __name__ == "__main__":
    main()
