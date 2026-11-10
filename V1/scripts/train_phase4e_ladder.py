#!/usr/bin/env python3
"""Phase 4e ladder: improve Barata DQN on Phase 1 (rescaled features∥probs) setting.

Rungs L0–L6 controlled by configs/phase4e_L*.yaml. Resume per seed.
L6 is post-hoc: L5 trainer + prior-corrected probs only (drop 512-d features).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import QNetwork, ReplayBuffer, select_action, train_dqn_step, train_dqn_step_standard
from src.baselines.expected_cost import expected_reward_predict
from src.cnn.calibration import class_prior, prior_correct
from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle
from src.envs.diagnosis_onestep import OneStepDiagnosisEnv
from src.evaluation.metrics import evaluate_classifier, evaluate_predictions, summarize_metrics
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE

ISIC_RESCALE = 10015.0 / 5000.0  # Phase 1 reproduction scale


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_greedy(q_net: QNetwork, states: np.ndarray, device: torch.device, batch: int = 256) -> np.ndarray:
    q_net.eval()
    preds = []
    for i in range(0, len(states), batch):
        s = torch.tensor(states[i : i + batch], dtype=torch.float32, device=device)
        preds.append(torch.argmax(q_net(s), dim=1).cpu().numpy())
    return np.concatenate(preds)


def build_phase1_states(ham, test, train_idx, prior_correct_probs: bool, state_mode: str = "features_probs"):
    """Phase 1 states: features∥probs (default) or probs-only; optional prior correction."""
    ham_p = ham.probs.astype(np.float32)
    test_p = test.probs.astype(np.float32)
    if prior_correct_probs:
        pri = class_prior(ham.labels[train_idx])
        ham_p = prior_correct(ham_p, pri).astype(np.float32)
        test_p = prior_correct(test_p, pri).astype(np.float32)
    mode = str(state_mode).lower()
    if mode in ("probs", "probs_only"):
        return ham_p.copy(), test_p.copy(), ham_p, test_p
    ham_f = ham.features.astype(np.float32)
    test_f = (test.features * ISIC_RESCALE).astype(np.float32)
    ham_states = np.concatenate([ham_f, ham_p], axis=1)
    test_states = np.concatenate([test_f, test_p], axis=1)
    return ham_states, test_states, ham_p, test_p


def train_one_seed(cfg, seed, train_states, train_labels, val_states, val_labels, device):
    set_seed(seed)
    q = QNetwork(cfg["n_features"], cfg["n_classes"], cfg["n_actions"], cfg["dropout"]).to(device)
    tgt = QNetwork(cfg["n_features"], cfg["n_classes"], cfg["n_actions"], cfg["dropout"]).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["learning_rate"])
    buf = ReplayBuffer(cfg["replay_capacity"])
    env = OneStepDiagnosisEnv(
        train_states,
        train_labels,
        n_patients=cfg["n_patients_per_episode"],
        reward_table=DIAGNOSIS_REWARD_TABLE,
        balanced=True,
        seed=seed,
    )
    eps = float(cfg["epsilon_start"])
    eps_min = float(cfg["epsilon_min"])
    eps_interval = eps - eps_min
    eps_decay = float(cfg["epsilon_decay_frames"])
    frame = 0
    history = []
    best = None
    best_state = None
    td_mode = cfg.get("td_mode", "skinrl")  # skinrl | standard
    loss_name = cfg.get("loss", "huber")
    val_every = int(cfg.get("val_every", 1))
    t0 = time.time()

    for episode in range(cfg["n_episodes"]):
        state = env.reset()
        done = False
        ep_r = 0.0
        while not done:
            frame += 1
            if frame < cfg["warmup_random_frames"] or np.random.rand() < eps:
                action = int(np.random.randint(cfg["n_actions"]))
            else:
                action = select_action(q, state, 0.0, cfg["n_actions"], device)
            eps = max(eps_min, eps - eps_interval / eps_decay)
            next_state, reward, done, _ = env.step(action)
            buf.push(state, action, reward, next_state, done)
            state = next_state
            ep_r += reward
            if frame % cfg["update_every"] == 0 and len(buf) > cfg["min_replay_before_train"]:
                if td_mode == "skinrl":
                    train_dqn_step(q, tgt, opt, buf, cfg["batch_size"], cfg["gamma"], device)
                else:
                    train_dqn_step_standard(
                        q, tgt, opt, buf, cfg["batch_size"], cfg["gamma"], device, loss=loss_name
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
            score = (vm["mean_reward"], vm["balanced_accuracy"])
            if best is None or score > best:
                best = score
                best_state = deepcopy(q.state_dict())
            if (episode + 1) % max(val_every, 25) == 0:
                print(
                    f"seed={seed} ep={episode+1}/{cfg['n_episodes']} "
                    f"val_R={vm['mean_reward']:.3f} mism={vm['malignant_mismanagement']:.3f} eps={eps:.3f}"
                )
        history.append(row)

    if best_state is not None:
        q.load_state_dict(best_state)
    return q, history, time.time() - t0, float(eps), int(frame)


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    device = resolve_device(cfg.get("device", "mps"))
    rung = cfg["rung"]
    state_mode = str(cfg.get("state_mode", "features_probs"))
    print(
        f"device={device} rung={rung} td={cfg.get('td_mode')} loss={cfg.get('loss')} "
        f"n_patients={cfg['n_patients_per_episode']} n_ep={cfg['n_episodes']} "
        f"prior_correct={cfg.get('prior_correct_probs', False)} state_mode={state_mode}"
    )

    ham = load_ham_skin_rl_bundle()
    test = load_isic_test_bundle()
    train_idx, val_idx = lesion_level_split(
        ham.lesion_ids, ham.labels, cfg["val_fraction"], cfg["split_seed"]
    )
    ham_states, test_states, ham_p, test_p = build_phase1_states(
        ham,
        test,
        train_idx,
        bool(cfg.get("prior_correct_probs", False)),
        state_mode=state_mode,
    )
    train_states, train_labels = ham_states[train_idx], ham.labels[train_idx]
    val_states, val_labels = ham_states[val_idx], ham.labels[val_idx]

    n_decisions = int(cfg["n_episodes"]) * int(cfg["n_patients_per_episode"])
    run_root = ROOT / "results" / "raw" / cfg["run_id"]
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "config.yaml").write_text(Path(config_path).read_text())
    (run_root / "split.json").write_text(
        json.dumps(
            {
                "split": "lesion_level_GroupShuffleSplit",
                "split_seed": cfg["split_seed"],
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_test": int(len(test.labels)),
                "n_lesion_decisions": n_decisions,
                "isic_feature_rescale": ISIC_RESCALE,
                "prior_correct_probs": bool(cfg.get("prior_correct_probs", False)),
                "state_mode": state_mode,
                "n_features": int(cfg["n_features"]),
                "n_classes": int(cfg["n_classes"]),
                "rung": rung,
                "post_hoc": bool(cfg.get("post_hoc", False)),
                "class_names": CLASS_NAMES,
            },
            indent=2,
        )
    )

    seed_rows = []
    for seed in cfg["seeds"]:
        seed_dir = run_root / f"seed_{seed}"
        if (seed_dir / "q_network.pt").exists() and (seed_dir / "metrics.json").exists():
            row = json.loads((seed_dir / "metrics.json").read_text())
            seed_rows.append(row)
            print(f"=== seed {seed}: resume skip ===")
            continue
        print(f"\n=== training seed {seed} rung={rung} ===")
        q, history, elapsed, final_eps, frames = train_one_seed(
            cfg, seed, train_states, train_labels, val_states, val_labels, device
        )
        seed_dir.mkdir(parents=True, exist_ok=True)
        torch.save(q.state_dict(), seed_dir / "q_network.pt")
        hist_val = [h for h in history if "val_mean_reward" in h]
        (seed_dir / "history.json").write_text(json.dumps(hist_val, indent=2))
        val_m = evaluate_predictions(
            val_labels, predict_greedy(q, val_states, device), reward_table=DIAGNOSIS_REWARD_TABLE
        )
        test_m = evaluate_predictions(
            test.labels, predict_greedy(q, test_states, device), reward_table=DIAGNOSIS_REWARD_TABLE
        )
        row = {
            "seed": seed,
            "wall_clock_sec": elapsed,
            "final_epsilon": final_eps,
            "frames": frames,
            "val": val_m,
            "test": test_m,
        }
        (seed_dir / "metrics.json").write_text(json.dumps(row, indent=2))
        seed_rows.append(row)
        print(
            f"seed={seed} {elapsed/60:.1f} min | ISIC R={test_m['mean_reward']:.3f} "
            f"mism={test_m['malignant_mismanagement']:.3f} bacc={test_m['balanced_accuracy']:.3f}"
        )

    # Reference: E[R] on same probs
    er_test = evaluate_predictions(
        test.labels, expected_reward_predict(test_p, DIAGNOSIS_REWARD_TABLE), reward_table=DIAGNOSIS_REWARD_TABLE
    )
    er_val = evaluate_predictions(
        val_labels, expected_reward_predict(ham_p[val_idx], DIAGNOSIS_REWARD_TABLE), reward_table=DIAGNOSIS_REWARD_TABLE
    )
    cnn_test = evaluate_classifier(test_p, test.labels)

    summary = {
        "run_id": cfg["run_id"],
        "rung": rung,
        "n_lesion_decisions": n_decisions,
        "td_mode": cfg.get("td_mode"),
        "loss": cfg.get("loss"),
        "prior_correct_probs": bool(cfg.get("prior_correct_probs", False)),
        "state_mode": state_mode,
        "n_features": int(cfg["n_features"]),
        "n_classes": int(cfg["n_classes"]),
        "post_hoc": bool(cfg.get("post_hoc", False)),
        "hardware": {"platform": platform.platform(), "device": str(device)},
        "cnn_test": cnn_test,
        "expected_reward_test": er_test,
        "expected_reward_val": er_val,
        "rl_test_summary": summarize_metrics([r["test"] for r in seed_rows]),
        "rl_val_summary": summarize_metrics([r["val"] for r in seed_rows]),
        "seeds": seed_rows,
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"SUMMARY rung={rung} ISIC R={summary['rl_test_summary']['mean_reward']['mean']:.3f}±"
        f"{summary['rl_test_summary']['mean_reward']['std']:.3f} | "
        f"mism={summary['rl_test_summary']['malignant_mismanagement']['mean']:.3f} | "
        f"E[R]={er_test['mean_reward']:.3f}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_phase4e_ladder.py configs/phase4e_L0.yaml")
        sys.exit(1)
    main(sys.argv[1])
