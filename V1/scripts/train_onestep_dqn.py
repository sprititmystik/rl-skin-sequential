#!/usr/bin/env python3
"""Train one-step diagnosis DQN (Phase 1 baseline)."""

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

from src.agents.dqn import QNetwork, ReplayBuffer, select_action, train_dqn_step
from src.data.ham_features import (
    lesion_level_split,
    load_ham_skin_rl_bundle,
    load_isic_test_bundle,
    load_oof_bundle,
)
from src.envs.diagnosis_onestep import OneStepDiagnosisEnv
from src.evaluation.metrics import evaluate_classifier, evaluate_predictions, summarize_metrics
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE, DIAGNOSIS_REWARD_TABLE_WITH_REFER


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
        q = q_net(s)
        preds.append(torch.argmax(q, dim=1).cpu().numpy())
    return np.concatenate(preds)


def train_one_seed(
    cfg: dict,
    seed: int,
    train_states,
    train_labels,
    val_states,
    val_labels,
    device: torch.device,
    reward_table: np.ndarray,
):
    set_seed(seed)
    q_net = QNetwork(
        n_features=cfg["n_features"],
        n_classes=cfg["n_classes"],
        n_actions=cfg["n_actions"],
        dropout=cfg["dropout"],
    ).to(device)
    target_net = QNetwork(
        n_features=cfg["n_features"],
        n_classes=cfg["n_classes"],
        n_actions=cfg["n_actions"],
        dropout=cfg["dropout"],
    ).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg["learning_rate"])
    buffer = ReplayBuffer(cfg["replay_capacity"])
    env = OneStepDiagnosisEnv(
        train_states,
        train_labels,
        n_patients=cfg["n_patients_per_episode"],
        reward_table=reward_table,
        balanced=True,
        seed=seed,
    )

    epsilon = float(cfg["epsilon_start"])
    eps_min = float(cfg["epsilon_min"])
    eps_interval = epsilon - eps_min
    eps_decay = float(cfg["epsilon_decay_frames"])
    frame = 0
    history = []
    best_bacc = None  # stores (mean_reward, balanced_accuracy) for checkpointing
    best_state = None

    t0 = time.time()
    for episode in range(cfg["n_episodes"]):
        state = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            frame += 1
            if frame < cfg["warmup_random_frames"] or np.random.rand() < epsilon:
                action = int(np.random.randint(cfg["n_actions"]))
            else:
                action = select_action(q_net, state, epsilon=0.0, n_actions=cfg["n_actions"], device=device)

            epsilon = max(eps_min, epsilon - eps_interval / eps_decay)
            next_state, reward, done, _ = env.step(action)
            buffer.push(state, action, reward, next_state, done)
            state = next_state
            ep_reward += reward

            if frame % cfg["update_every"] == 0 and len(buffer) > cfg["min_replay_before_train"]:
                train_dqn_step(
                    q_net,
                    target_net,
                    optimizer,
                    buffer,
                    batch_size=cfg["batch_size"],
                    gamma=cfg["gamma"],
                    device=device,
                )

            if frame % cfg["target_update_every"] == 0:
                target_net.load_state_dict(q_net.state_dict())

        # validation (eval mode); restore train mode so dropout stays on
        val_pred = predict_greedy(q_net, val_states, device)
        val_metrics = evaluate_predictions(val_labels, val_pred, reward_table=reward_table)
        q_net.train()
        history.append(
            {
                "episode": episode,
                "train_episode_reward": ep_reward,
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_mean_reward": val_metrics["mean_reward"],
                "val_mel_sensitivity": val_metrics["mel_sensitivity"],
                "val_refer_rate": val_metrics.get("refer_rate", 0.0),
                "epsilon": epsilon,
            }
        )
        # Skin_RL keeps both best-bacc and best-reward checkpoints; we keep best val reward
        # (closer to the RL objective) and break ties with balanced accuracy.
        score = (val_metrics["mean_reward"], val_metrics["balanced_accuracy"])
        if best_state is None or score > best_bacc:
            best_bacc = score
            best_state = deepcopy(q_net.state_dict())
        if (episode + 1) % 25 == 0:
            print(
                f"seed={seed} ep={episode+1}/{cfg['n_episodes']} "
                f"val_bacc={val_metrics['balanced_accuracy']:.3f} "
                f"val_R={val_metrics['mean_reward']:.3f} "
                f"mel={val_metrics['mel_sensitivity']:.3f} eps={epsilon:.3f}"
            )

    if best_state is not None:
        q_net.load_state_dict(best_state)
    elapsed = time.time() - t0
    return q_net, history, elapsed, float(epsilon)


def build_states(bundle, mode: str) -> np.ndarray:
    mode = mode.lower()
    if mode in ("full", "features_probs"):
        return bundle.states
    if mode in ("probs", "probs_only"):
        if hasattr(bundle, "states_probs"):
            return bundle.states_probs
        return bundle.probs.astype(np.float32)
    if mode in ("probs_unc", "probs_uncertainty"):
        return bundle.states_probs_unc
    raise ValueError(f"Unknown state_mode={mode}")


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    device = resolve_device(cfg.get("device", "mps"))
    state_mode = cfg.get("state_mode", "full")
    data_source = cfg.get("data_source", "skin_rl")
    use_refer = bool(cfg.get("use_refer", False))
    reward_table = DIAGNOSIS_REWARD_TABLE_WITH_REFER if use_refer else DIAGNOSIS_REWARD_TABLE
    print(
        f"device={device} platform={platform.platform()} "
        f"state_mode={state_mode} data_source={data_source} use_refer={use_refer}"
    )

    # Architecture from state mode (flat state → n_classes=0)
    if state_mode in ("probs", "probs_only"):
        cfg = {**cfg, "n_features": 7, "n_classes": 0, "n_actions": cfg.get("n_actions", 7)}
    elif state_mode in ("probs_unc", "probs_uncertainty"):
        cfg = {
            **cfg,
            "n_features": 9,
            "n_classes": 0,
            "n_actions": cfg.get("n_actions", 8 if use_refer else 7),
        }

    if data_source == "oof":
        ham = load_oof_bundle("ham")
        test = load_oof_bundle("isic_test")
        assert ham.lesion_ids is not None
        train_idx, val_idx = lesion_level_split(
            ham.lesion_ids, ham.labels, val_fraction=cfg["val_fraction"], seed=cfg["split_seed"]
        )
    else:
        ham = load_ham_skin_rl_bundle()
        test = load_isic_test_bundle()
        train_idx, val_idx = lesion_level_split(
            ham.lesion_ids, ham.labels, val_fraction=cfg["val_fraction"], seed=cfg["split_seed"]
        )

    ham_states = build_states(ham, state_mode)
    train_states, train_labels = ham_states[train_idx], ham.labels[train_idx]
    val_states, val_labels = ham_states[val_idx], ham.labels[val_idx]
    test_states = build_states(test, state_mode)
    cnn_val = evaluate_classifier(ham.probs[val_idx], val_labels)
    cnn_test = evaluate_classifier(test.probs, test.labels)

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
                "class_names": CLASS_NAMES,
            },
            indent=2,
        )
    )

    seed_rows = []
    for seed in cfg["seeds"]:
        print(f"\n=== training seed {seed} ===")
        q_net, history, elapsed, final_eps = train_one_seed(
            cfg, seed, train_states, train_labels, val_states, val_labels, device, reward_table
        )
        seed_dir = run_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        torch.save(q_net.state_dict(), seed_dir / "q_network.pt")
        (seed_dir / "history.json").write_text(json.dumps(history, indent=2))

        val_pred = predict_greedy(q_net, val_states, device)
        test_pred = predict_greedy(q_net, test_states, device)
        val_m = evaluate_predictions(val_labels, val_pred, reward_table=reward_table)
        test_m = evaluate_predictions(test.labels, test_pred, reward_table=reward_table)
        row = {
            "seed": seed,
            "wall_clock_sec": elapsed,
            "final_epsilon": final_eps,
            "val": val_m,
            "test": test_m,
        }
        (seed_dir / "metrics.json").write_text(json.dumps(row, indent=2))
        seed_rows.append(row)
        print(
            f"seed={seed} done in {elapsed/60:.1f} min | "
            f"test acc={test_m['accuracy']:.3f} bacc={test_m['balanced_accuracy']:.3f} "
            f"mel={test_m['mel_sensitivity']:.3f} bcc={test_m['bcc_sensitivity']:.3f}"
        )

    summary = {
        "run_id": cfg["run_id"],
        "hardware": {
            "platform": platform.platform(),
            "device": str(device),
            "machine": platform.machine(),
        },
        "cnn_val": cnn_val,
        "cnn_test": cnn_test,
        "rl_test_summary": summarize_metrics([r["test"] for r in seed_rows]),
        "rl_val_summary": summarize_metrics([r["val"] for r in seed_rows]),
        "state_mode": state_mode,
        "n_episodes": cfg["n_episodes"],
        "paper_reference": {
            "cnn_balanced_accuracy": 0.778,
            "cnn_mel_sens": 0.614,
            "cnn_bcc_sens": 0.796,
            "rl_balanced_accuracy": 0.792,
            "rl_mel_sens": 0.795,
            "rl_bcc_sens": 0.871,
        },
        "seeds": seed_rows,
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY (test, mean±std) ===")
    for k, v in summary["rl_test_summary"].items():
        print(f"{k}: {v['mean']:.4f} ± {v['std']:.4f}")
    print("CNN test mel/bcc/acc:", cnn_test["mel_sensitivity"], cnn_test["bcc_sensitivity"], cnn_test["accuracy"])
    print("Wrote", run_root / "summary.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_onestep_dqn.py configs/phase1_onestep_dqn.yaml")
        sys.exit(1)
    main(sys.argv[1])
