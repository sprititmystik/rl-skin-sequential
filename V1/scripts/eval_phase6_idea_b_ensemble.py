#!/usr/bin/env python3
"""Phase 6 Idea B: seed ensemble of frozen L5 and 4f-C checkpoints.

HAM val chooses mean-Q vs majority; ISIC evaluated once with the frozen choice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.double_dqn import select_action_masked
from src.agents.dqn import QNetwork, ResidualQNetwork
from src.baselines.expected_cost import expected_reward_predict
from src.cnn.calibration import class_prior, prior_correct
from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle, load_oof_bundle
from src.data.metadata_features import MetadataEncoder
from src.envs.sequential_diagnosis import (
    ACT_REFER,
    ACT_REQUEST_META,
    ACT_REQUEST_UNC,
    N_ACTIONS,
    N_DIAG,
    SequentialDiagnosisEnv,
)
from src.evaluation.metrics import evaluate_predictions
from src.rewards import DIAGNOSIS_REWARD_TABLE, reward_table_with_refer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ISIC_RESCALE = 10015.0 / 5000.0
T7 = DIAGNOSIS_REWARD_TABLE
RT = reward_table_with_refer(-1.0)
L5_ISIC_R = 0.6585042953491211
L5_ISIC_MISM = 0.08859934853420195
C4F_ISIC_NETR = 0.5286300463269359
GATED_C05 = 0.5448974362885535


def fit_logit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0)).fit(X, y)


def log_probs(p, eps=1e-8):
    p = np.clip(p, eps, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


@torch.no_grad()
def q_batch(nets, states, device, batch=256):
    """Return (n_nets, n, n_actions) Q values."""
    outs = []
    for q in nets:
        q.eval()
        chunks = []
        for i in range(0, len(states), batch):
            t = torch.tensor(states[i : i + batch], dtype=torch.float32, device=device)
            chunks.append(q(t).cpu().numpy())
        outs.append(np.concatenate(chunks, axis=0))
    return np.stack(outs, axis=0)


def pred_mean_q(q_stack):
    return np.argmax(q_stack.mean(axis=0), axis=1)


def pred_majority(q_stack):
    votes = np.argmax(q_stack, axis=2)  # (n_nets, n)
    mode = stats.mode(votes, axis=0, keepdims=False)
    return np.asarray(mode.mode, dtype=np.int64)


def build_l5_states(ham, test, train_idx):
    pri = class_prior(ham.labels[train_idx])
    ham_p = prior_correct(ham.probs.astype(np.float32), pri).astype(np.float32)
    test_p = prior_correct(test.probs.astype(np.float32), pri).astype(np.float32)
    ham_s = np.concatenate([ham.features.astype(np.float32), ham_p], axis=1)
    test_s = np.concatenate([(test.features * ISIC_RESCALE).astype(np.float32), test_p], axis=1)
    return ham_s, test_s, test_p


def load_l5_nets(device):
    nets = []
    root = ROOT / "results/raw/phase4e_L5"
    for sd in sorted(root.glob("seed_*")):
        if not (sd / "q_network.pt").exists():
            continue
        q = QNetwork(512, 7, 7, 0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        nets.append(q)
    return nets


def load_4fc_nets(device):
    nets = []
    root = ROOT / "results/raw/phase4f_c_c0p05"
    for sd in sorted(root.glob("seed_*")):
        if not (sd / "q_network.pt").exists():
            continue
        q = ResidualQNetwork(12, 0, N_ACTIONS, 0.05, reward_table=T7).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        nets.append(q)
    return nets


@torch.no_grad()
def ensemble_action(nets, obs, mask, method, device):
    legal = np.flatnonzero(mask)
    if len(legal) == 0:
        return int(ACT_REFER)
    s = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    qs = np.stack([q(s)[0].cpu().numpy() for q in nets], axis=0)
    if method == "mean_q":
        q = qs.mean(axis=0)
        q_m = np.full_like(q, -1e9)
        q_m[legal] = q[legal]
        return int(np.argmax(q_m))
    # majority of greedy legal actions
    acts = []
    for row in qs:
        q_m = np.full_like(row, -1e9)
        q_m[legal] = row[legal]
        acts.append(int(np.argmax(q_m)))
    return int(stats.mode(np.asarray(acts), keepdims=False).mode)


@torch.no_grad()
def rollout_ensemble(nets, env, indices, info_cost, method, device):
    table_r, costs, meta_req, unc_req, preds = [], [], [], [], []
    for idx in indices:
        obs, info = env.reset(options={"index": int(idx)})
        label = int(info["label"])
        ep_cost = 0.0
        did_meta = did_unc = False
        pred = None
        done = False
        while not done:
            a = ensemble_action(nets, obs, env.action_masks(), method, device)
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
    labels = env.labels[np.asarray(indices, dtype=np.int64)]
    m = dict(evaluate_predictions(labels, np.asarray(preds), reward_table=RT))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["mean_info_cost"] = float(np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = ROOT / "results/raw/phase6_idea_b_ensemble"
    out.mkdir(parents=True, exist_ok=True)
    report = {"idea": "B", "device": str(device)}

    # ---- L5 one-step ----
    print("=== L5 ensemble ===")
    ham = load_ham_skin_rl_bundle()
    test = load_isic_test_bundle()
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    ham_s, test_s, test_p = build_l5_states(ham, test, train_idx)
    nets = load_l5_nets(device)
    assert len(nets) == 5, len(nets)
    q_val = q_batch(nets, ham_s[val_idx], device)
    y_val = ham.labels[val_idx]
    pred_mq = pred_mean_q(q_val)
    pred_maj = pred_majority(q_val)
    m_mq = evaluate_predictions(y_val, pred_mq, reward_table=T7)
    m_maj = evaluate_predictions(y_val, pred_maj, reward_table=T7)
    # single-seed means on val for reference
    single_val = [
        evaluate_predictions(y_val, np.argmax(q_val[i], axis=1), reward_table=T7) for i in range(len(nets))
    ]
    single_r = float(np.mean([m["mean_reward"] for m in single_val]))
    chosen_l5 = "mean_q" if m_mq["mean_reward"] >= m_maj["mean_reward"] else "majority"
    print(
        f"L5 HAM val: mean_q R={m_mq['mean_reward']:.4f} maj R={m_maj['mean_reward']:.4f} "
        f"single-mean R={single_r:.4f} → freeze {chosen_l5}"
    )

    # ISIC once
    q_test = q_batch(nets, test_s, device)
    pred_isic = pred_mean_q(q_test) if chosen_l5 == "mean_q" else pred_majority(q_test)
    m_isic = evaluate_predictions(test.labels, pred_isic, reward_table=T7)
    er = evaluate_predictions(test.labels, expected_reward_predict(test_p, T7), reward_table=T7)
    single_isic = [
        evaluate_predictions(test.labels, np.argmax(q_test[i], axis=1), reward_table=T7) for i in range(len(nets))
    ]
    l5_success = bool(
        m_isic["mean_reward"] >= L5_ISIC_R + 0.01 or m_isic["malignant_mismanagement"] <= L5_ISIC_MISM - 0.01
    )
    report["l5"] = {
        "n_seeds": len(nets),
        "ham_val": {
            "mean_q": {k: float(m_mq[k]) for k in ("mean_reward", "malignant_mismanagement", "balanced_accuracy", "mel_sensitivity")},
            "majority": {k: float(m_maj[k]) for k in ("mean_reward", "malignant_mismanagement", "balanced_accuracy", "mel_sensitivity")},
            "single_seed_mean_reward": single_r,
            "chosen_method": chosen_l5,
        },
        "isic": {
            **{k: float(m_isic[k]) for k in (
                "mean_reward", "malignant_mismanagement", "balanced_accuracy",
                "mel_sensitivity", "bcc_sensitivity", "benign_false_alarm",
            )},
            "expected_reward_mean_reward": float(er["mean_reward"]),
            "single_seed_mean_reward": float(np.mean([m["mean_reward"] for m in single_isic])),
            "single_seed_mean_mism": float(np.mean([m["malignant_mismanagement"] for m in single_isic])),
        },
        "success_prereg": l5_success,
        "thresholds": {"L5_R": L5_ISIC_R, "L5_mism": L5_ISIC_MISM},
    }
    print(
        f"L5 ISIC ({chosen_l5}): R={m_isic['mean_reward']:.4f} mism={m_isic['malignant_mismanagement']:.4f} "
        f"vs L5 {L5_ISIC_R:.4f}/{L5_ISIC_MISM:.4f} → success={l5_success}"
    )

    # ---- 4f-C c=0.05 ----
    print("=== 4f-C ensemble ===")
    ham_oof = load_oof_bundle("ham", source="oof_prior")
    train_idx2, val_idx2 = lesion_level_split(ham_oof.lesion_ids, ham_oof.labels, 0.2, 111)
    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    probs_a, probs_b = fused["probs_a"], fused["probs_b"]
    nets_c = load_4fc_nets(device)
    assert len(nets_c) >= 3, len(nets_c)  # Phase 5: headline 5-seed fill
    ham_env = SequentialDiagnosisEnv(
        probs_a,
        ham_oof.labels,
        np.zeros((len(ham_oof.labels), 0), np.float32),
        ham_oof.pred_entropy,
        ham_oof.mutual_info,
        info_cost=0.05,
        max_steps=3,
        seed=0,
        state_mode="fused",
        probs_b=probs_b,
    )
    m_mq_c = rollout_ensemble(nets_c, ham_env, val_idx2, 0.05, "mean_q", device)
    m_maj_c = rollout_ensemble(nets_c, ham_env, val_idx2, 0.05, "majority", device)
    chosen_c = "mean_q" if m_mq_c["mean_net_reward"] >= m_maj_c["mean_net_reward"] else "majority"
    print(
        f"4f-C HAM val: mean_q netR={m_mq_c['mean_net_reward']:.4f} maj netR={m_maj_c['mean_net_reward']:.4f} "
        f"→ freeze {chosen_c}"
    )

    # ISIC fold-avg once
    enc = MetadataEncoder.fit(ham_oof.meta)
    clf_a = fit_logit(log_probs(ham_oof.probs), ham_oof.labels)
    clf_b = fit_logit(np.concatenate([log_probs(ham_oof.probs), enc.transform(ham_oof.meta)], axis=1), ham_oof.labels)
    folds = np.load(ROOT / "features/oof_prior/isic_test_folds/folds.npz")
    y = folds["labels"].astype(np.int64)
    ids = folds["image_ids"].astype(str)
    isic = load_oof_bundle("isic_test", source="oof_prior")
    m_isic_meta = enc.transform(isic.meta.set_index("image_id").loc[ids].reset_index())
    n_folds = folds["fold_means"].shape[0]
    ent, mi = folds["fold_ents"], folds["fold_mis"]
    pa_folds = [clf_a.predict_proba(log_probs(folds["fold_means"][f])).astype(np.float32) for f in range(n_folds)]
    pb_folds = [
        clf_b.predict_proba(np.concatenate([log_probs(folds["fold_means"][f]), m_isic_meta], 1)).astype(np.float32)
        for f in range(n_folds)
    ]
    fold_rows = []
    for f in range(n_folds):
        env = SequentialDiagnosisEnv(
            pa_folds[f],
            y,
            np.zeros((len(y), 0), np.float32),
            ent[f],
            mi[f],
            info_cost=0.05,
            max_steps=3,
            seed=0,
            state_mode="fused",
            probs_b=pb_folds[f],
        )
        fold_rows.append(rollout_ensemble(nets_c, env, np.arange(len(y)), 0.05, chosen_c, device))
    keys = [k for k, v in fold_rows[0].items() if isinstance(v, (int, float, np.floating, np.integer))]
    isic_c = {k: float(np.mean([r[k] for r in fold_rows])) for k in keys}
    c_success = bool(
        isic_c["mean_net_reward"] >= C4F_ISIC_NETR + 0.01 or isic_c["mean_net_reward"] >= GATED_C05 - 0.005
    )
    report["phase4f_c_c0p05"] = {
        "n_seeds": len(nets_c),
        "ham_val": {
            "mean_q_net_reward": float(m_mq_c["mean_net_reward"]),
            "majority_net_reward": float(m_maj_c["mean_net_reward"]),
            "chosen_method": chosen_c,
        },
        "isic": isic_c,
        "success_prereg": c_success,
        "thresholds": {"4fC_netR": C4F_ISIC_NETR, "gated": GATED_C05},
    }
    print(
        f"4f-C ISIC ({chosen_c}): netR={isic_c['mean_net_reward']:.4f} "
        f"vs 4fC {C4F_ISIC_NETR:.4f} / gated-0.005={GATED_C05-0.005:.4f} → success={c_success}"
    )

    report["overall_pass"] = bool(l5_success or c_success)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print("Wrote", out / "summary.json")
    print("OVERALL Idea B pass (either arm):", report["overall_pass"])


if __name__ == "__main__":
    main()
