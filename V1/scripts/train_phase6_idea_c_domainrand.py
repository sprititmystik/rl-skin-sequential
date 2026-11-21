#!/usr/bin/env python3
"""Phase 6 Idea C: L5 one-step + train-only prior/temp randomisation on released-model probs.

Same CNN/probs as L5 and E[R]=0.749. Features unperturbed. Eval without rand.
ISIC touched once after 3-seed HAM freeze.
"""

from __future__ import annotations

import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import QNetwork, ReplayBuffer, select_action, train_dqn_step_standard
from src.baselines.expected_cost import expected_reward_predict
from src.cnn.calibration import class_prior, prior_correct
from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle
from src.evaluation.metrics import evaluate_predictions, summarize_metrics
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE, diagnosis_reward

ISIC_RESCALE = 10015.0 / 5000.0
L5_ISIC_R = 0.6585042953491211
L5_ISIC_MISM = 0.08859934853420195
L5_VAL_MISM = 0.1075794621026895
L5_VAL_R = 1.075317120552063


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def reweight_probs(p: np.ndarray, w: np.ndarray, pi: np.ndarray, T: float, eps: float = 1e-8) -> np.ndarray:
    x = np.clip(p, eps, 1.0) * (w / np.maximum(pi, eps))
    x = np.power(x, 1.0 / float(T))
    return (x / x.sum()).astype(np.float32)


@torch.no_grad()
def predict_greedy(q_net, states, device, batch=256):
    q_net.eval()
    preds = []
    for i in range(0, len(states), batch):
        s = torch.tensor(states[i : i + batch], dtype=torch.float32, device=device)
        preds.append(torch.argmax(q_net(s), dim=1).cpu().numpy())
    return np.concatenate(preds)


def build_states(ham, test, train_idx):
    pri = class_prior(ham.labels[train_idx])
    ham_p = prior_correct(ham.probs.astype(np.float32), pri).astype(np.float32)
    test_p = prior_correct(test.probs.astype(np.float32), pri).astype(np.float32)
    ham_f = ham.features.astype(np.float32)
    test_f = (test.features * ISIC_RESCALE).astype(np.float32)
    ham_s = np.concatenate([ham_f, ham_p], axis=1)
    test_s = np.concatenate([test_f, test_p], axis=1)
    return ham_s, test_s, ham_f, ham_p, test_p, pri


def train_one_seed(cfg, seed, train_feat, train_probs, train_labels, class_to_idxs, pi, val_states, val_labels, device):
    set_seed(seed)
    q = QNetwork(cfg["n_features"], cfg["n_classes"], cfg["n_actions"], cfg["dropout"]).to(device)
    tgt = QNetwork(cfg["n_features"], cfg["n_classes"], cfg["n_actions"], cfg["dropout"]).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["learning_rate"])
    buf = ReplayBuffer(cfg["replay_capacity"])
    eps = float(cfg["epsilon_start"])
    eps_min = float(cfg["epsilon_min"])
    eps_interval = eps - eps_min
    eps_decay = float(cfg["epsilon_decay_frames"])
    frame = 0
    history = []
    best = None
    best_state = None
    val_every = int(cfg.get("val_every", 1000))
    alpha = float(cfg.get("dirichlet_alpha", 20.0))
    t_lo, t_hi = float(cfg.get("temp_low", 0.7)), float(cfg.get("temp_high", 1.4))
    t0 = time.time()
    rng = np.random.default_rng(seed)

    for episode in range(cfg["n_episodes"]):
        w = rng.dirichlet(alpha * pi).astype(np.float64)
        T = float(rng.uniform(t_lo, t_hi))
        cls = int(rng.choice(7, p=w / w.sum()))
        pool = class_to_idxs[cls]
        idx = int(rng.choice(pool))
        p = reweight_probs(train_probs[idx], w, pi, T)
        state = np.concatenate([train_feat[idx], p]).astype(np.float32)
        gt = int(train_labels[idx])

        frame += 1
        if frame < cfg["warmup_random_frames"] or rng.random() < eps:
            action = int(rng.integers(0, cfg["n_actions"]))
        else:
            action = select_action(q, state, 0.0, cfg["n_actions"], device)
        eps = max(eps_min, eps - eps_interval / eps_decay)
        reward = diagnosis_reward(gt, action, DIAGNOSIS_REWARD_TABLE)
        # terminal one-lesion: next_state unused under y=r
        next_state = state.copy()
        buf.push(state, action, reward, next_state, True)
        ep_r = float(reward)

        if frame % cfg["update_every"] == 0 and len(buf) > cfg["min_replay_before_train"]:
            train_dqn_step_standard(
                q, tgt, opt, buf, cfg["batch_size"], cfg["gamma"], device, loss=cfg.get("loss", "mse")
            )
        if frame % cfg["target_update_every"] == 0:
            tgt.load_state_dict(q.state_dict())

        row = {"episode": episode, "train_episode_reward": ep_r, "epsilon": eps, "frame": frame}
        if (episode + 1) % val_every == 0 or episode == cfg["n_episodes"] - 1:
            vm = evaluate_predictions(
                val_labels, predict_greedy(q, val_states, device), reward_table=DIAGNOSIS_REWARD_TABLE
            )
            q.train()
            row.update(
                {
                    "val_mean_reward": vm["mean_reward"],
                    "val_balanced_accuracy": vm["balanced_accuracy"],
                    "val_mel_sensitivity": vm["mel_sensitivity"],
                    "val_malignant_mismanagement": vm["malignant_mismanagement"],
                }
            )
            score = (vm["mean_reward"], -vm["malignant_mismanagement"])
            if best is None or score > best:
                best = score
                best_state = deepcopy(q.state_dict())
            if (episode + 1) % max(val_every, 5000) == 0:
                print(
                    f"seed={seed} ep={episode+1}/{cfg['n_episodes']} "
                    f"val_R={vm['mean_reward']:.3f} mism={vm['malignant_mismanagement']:.3f} eps={eps:.3f}"
                )
        history.append(row)

    if best_state is not None:
        q.load_state_dict(best_state)
    return q, history, time.time() - t0, float(eps)


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    device = resolve_device(cfg.get("device", "mps"))
    print(f"device={device} Idea C domain-rand on released-model L5 states")

    ham = load_ham_skin_rl_bundle()
    test = load_isic_test_bundle()
    train_idx, val_idx = lesion_level_split(
        ham.lesion_ids, ham.labels, cfg["val_fraction"], cfg["split_seed"]
    )
    ham_s, test_s, ham_f, ham_p, test_p, pri = build_states(ham, test, train_idx)
    train_feat = ham_f[train_idx]
    train_probs = ham_p[train_idx]
    train_labels = ham.labels[train_idx]
    val_states, val_labels = ham_s[val_idx], ham.labels[val_idx]
    class_to_idxs = {c: np.where(train_labels == c)[0] for c in range(7)}
    for c, pool in class_to_idxs.items():
        if len(pool) == 0:
            raise RuntimeError(f"No train lesions for class {c}")

    run_root = ROOT / "results" / "raw" / cfg["run_id"]
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "config.yaml").write_text(Path(config_path).read_text())
    ceiling = L5_VAL_MISM + float(cfg.get("l5_val_mism_ceiling_delta", 0.02))

    seed_rows = []
    for seed in cfg["seeds"]:
        seed_dir = run_root / f"seed_{seed}"
        if (seed_dir / "q_network.pt").exists() and (seed_dir / "metrics.json").exists():
            seed_rows.append(json.loads((seed_dir / "metrics.json").read_text()))
            print(f"=== seed {seed}: resume skip ===")
            continue
        print(f"\n=== training seed {seed} ===")
        q, history, elapsed, eps = train_one_seed(
            cfg, seed, train_feat, train_probs, train_labels, class_to_idxs, pri, val_states, val_labels, device
        )
        seed_dir.mkdir(parents=True, exist_ok=True)
        torch.save(q.state_dict(), seed_dir / "q_network.pt")
        hist_val = [h for h in history if "val_mean_reward" in h]
        (seed_dir / "history.json").write_text(json.dumps(hist_val, indent=2))
        val_m = evaluate_predictions(
            val_labels, predict_greedy(q, val_states, device), reward_table=DIAGNOSIS_REWARD_TABLE
        )
        row = {"seed": seed, "wall_clock_sec": elapsed, "final_epsilon": eps, "val": val_m}
        (seed_dir / "metrics.json").write_text(json.dumps(row, indent=2))
        seed_rows.append(row)
        print(f"seed={seed} {elapsed/60:.1f} min | val_R={val_m['mean_reward']:.3f} mism={val_m['malignant_mismanagement']:.3f}")

    val_summ = summarize_metrics([r["val"] for r in seed_rows])
    ham_pass = bool(
        val_summ["mean_reward"]["mean"] >= L5_VAL_R - 0.02
        and val_summ["malignant_mismanagement"]["mean"] <= ceiling
    )
    print(f"HAM val gate: R={val_summ['mean_reward']['mean']:.3f} mism={val_summ['malignant_mismanagement']['mean']:.3f} pass={ham_pass}")

    # Official ISIC once
    print("\n=== official ISIC eval (once) ===")
    isic_rows = []
    for seed in cfg["seeds"]:
        sd = run_root / f"seed_{seed}"
        q = QNetwork(cfg["n_features"], cfg["n_classes"], cfg["n_actions"], cfg["dropout"]).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        m = evaluate_predictions(
            test.labels, predict_greedy(q, test_s, device), reward_table=DIAGNOSIS_REWARD_TABLE
        )
        isic_rows.append(m)
        met = json.loads((sd / "metrics.json").read_text())
        met["test"] = m
        (sd / "metrics.json").write_text(json.dumps(met, indent=2))
        print(f"seed={seed} ISIC R={m['mean_reward']:.3f} mism={m['malignant_mismanagement']:.3f}")

    er = evaluate_predictions(
        test.labels, expected_reward_predict(test_p, DIAGNOSIS_REWARD_TABLE), reward_table=DIAGNOSIS_REWARD_TABLE
    )
    summ = summarize_metrics(isic_rows)
    mean_r = summ["mean_reward"]["mean"]
    mean_mism = summ["malignant_mismanagement"]["mean"]
    success = bool(
        mean_r >= L5_ISIC_R + 0.02 and mean_r >= er["mean_reward"] - 0.03 and mean_mism <= L5_ISIC_MISM + 0.01
    )
    summary = {
        "run_id": cfg["run_id"],
        "idea": "C",
        "ham_val_summary": val_summ,
        "ham_val_gate_pass": ham_pass,
        "isic_summary": summ,
        "expected_reward_test": er,
        "success_prereg": success,
        "thresholds": {
            "L5_R": L5_ISIC_R,
            "L5_mism": L5_ISIC_MISM,
            "ER_R": float(er["mean_reward"]),
            "ER_minus_0.03": float(er["mean_reward"] - 0.03),
        },
        "seeds": [json.loads((run_root / f"seed_{s}" / "metrics.json").read_text()) for s in cfg["seeds"]],
        "class_names": CLASS_NAMES,
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"SUMMARY Idea C ISIC R={mean_r:.3f}±{summ['mean_reward']['std']:.3f} "
        f"mism={mean_mism:.3f} ER={er['mean_reward']:.3f} success={success} ham_gate={ham_pass}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_phase6_idea_c_domainrand.py configs/phase6_idea_c_domainrand_l5.yaml")
        sys.exit(1)
    main(sys.argv[1])
