#!/usr/bin/env python3
"""Phase 3+ one-step DQN trainer (correct terminal TD target).

Differences vs `train_onestep_dqn.py` (Phase 1 reproduction):
- TD target: y = r + γ maxQ' (1−done); on terminal steps y = r
  (Phase 1 / Skin_RL forces y = −1 on done, ignoring r).
- Default episode = one lesion (done=True after the decision).
- Loads OOF bundles when data_source=oof.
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

from src.agents.dqn import QNetwork, ReplayBuffer, select_action, train_dqn_step_standard
from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.envs.diagnosis_onestep import OneStepDiagnosisEnv
from src.evaluation.metrics import evaluate_classifier, evaluate_predictions, summarize_metrics
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE, reward_table_with_refer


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


def build_states(bundle, mode: str) -> np.ndarray:
    mode = mode.lower()
    if mode in ("probs", "probs_only"):
        return bundle.states_probs
    if mode in ("probs_unc", "probs_uncertainty"):
        return bundle.states_probs_unc
    raise ValueError(f"Unknown state_mode={mode}")


def train_one_seed(cfg, seed, train_states, train_labels, val_states, val_labels, device, reward_table):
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
    # One lesion per episode → every transition is terminal; correct TD uses y=r
    env = OneStepDiagnosisEnv(
        train_states,
        train_labels,
        n_patients=cfg.get("n_patients_per_episode", 1),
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
    best_score = None
    best_state = None
    t0 = time.time()

    val_every = int(cfg.get("val_every", 50))
    for episode in range(cfg["n_episodes"]):
        state = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            frame += 1
            if frame < cfg["warmup_random_frames"] or np.random.rand() < epsilon:
                action = int(np.random.randint(cfg["n_actions"]))
            else:
                action = select_action(q_net, state, 0.0, cfg["n_actions"], device)
            epsilon = max(eps_min, epsilon - eps_interval / eps_decay)
            next_state, reward, done, _ = env.step(action)
            buffer.push(state, action, reward, next_state, done)
            state = next_state
            ep_reward += reward

            if frame % cfg["update_every"] == 0 and len(buffer) > cfg["min_replay_before_train"]:
                train_dqn_step_standard(
                    q_net,
                    target_net,
                    optimizer,
                    buffer,
                    batch_size=cfg["batch_size"],
                    gamma=cfg["gamma"],
                    device=device,
                    loss=cfg.get("loss", "mse"),
                    huber_delta=float(cfg.get("huber_delta", 1.0)),
                )
            if frame % cfg["target_update_every"] == 0:
                target_net.load_state_dict(q_net.state_dict())

        row = {"episode": episode, "train_episode_reward": ep_reward, "epsilon": epsilon}
        if (episode + 1) % val_every == 0 or episode == cfg["n_episodes"] - 1:
            val_pred = predict_greedy(q_net, val_states, device)
            val_metrics = evaluate_predictions(val_labels, val_pred, reward_table=reward_table)
            q_net.train()
            row.update(
                {
                    "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "val_mean_reward": val_metrics["mean_reward"],
                    "val_mel_sensitivity": val_metrics["mel_sensitivity"],
                    "val_refer_rate": val_metrics.get("refer_rate", 0.0),
                }
            )
            score = (val_metrics["mean_reward"], val_metrics["balanced_accuracy"])
            if best_state is None or score > best_score:
                best_score = score
                best_state = deepcopy(q_net.state_dict())
            if (episode + 1) % max(val_every, 500) == 0:
                print(
                    f"seed={seed} ep={episode+1}/{cfg['n_episodes']} "
                    f"val_R={val_metrics['mean_reward']:.3f} "
                    f"bacc={val_metrics['balanced_accuracy']:.3f} "
                    f"refer={val_metrics.get('refer_rate', 0):.3f} eps={epsilon:.3f}"
                )
        history.append(row)

    if best_state is not None:
        q_net.load_state_dict(best_state)
    return q_net, history, time.time() - t0, float(epsilon)


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    device = resolve_device(cfg.get("device", "mps"))
    state_mode = cfg["state_mode"]
    refer_reward = float(cfg.get("refer_reward", -1.0))
    use_refer = bool(cfg.get("use_refer", False))
    reward_table = reward_table_with_refer(refer_reward) if use_refer else DIAGNOSIS_REWARD_TABLE

    if state_mode in ("probs", "probs_only"):
        cfg = {**cfg, "n_features": 7, "n_classes": 0}
    elif state_mode in ("probs_unc", "probs_uncertainty"):
        cfg = {**cfg, "n_features": 9, "n_classes": 0}

    features_source = cfg.get("features_source", "oof")
    loss_name = str(cfg.get("loss", "mse"))
    print(
        f"device={device} state_mode={state_mode} use_refer={use_refer} "
        f"refer_reward={refer_reward} n_patients={cfg.get('n_patients_per_episode', 1)} "
        f"features={features_source} loss={loss_name} td=standard (terminal y=r)"
    )

    ham = load_oof_bundle("ham", source=features_source)
    test = load_oof_bundle("isic_test", source=features_source)
    assert ham.lesion_ids is not None
    train_idx, val_idx = lesion_level_split(
        ham.lesion_ids, ham.labels, val_fraction=cfg["val_fraction"], seed=cfg["split_seed"]
    )
    ham_states = build_states(ham, state_mode)
    train_states, train_labels = ham_states[train_idx], ham.labels[train_idx]
    val_states, val_labels = ham_states[val_idx], ham.labels[val_idx]
    test_states = build_states(test, state_mode)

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
                "td_target": "standard_terminal_equals_r",
                "phase1_td": "skin_rl_force_minus_one_on_done",
                "class_names": CLASS_NAMES,
            },
            indent=2,
        )
    )

    seed_rows = []
    for seed in cfg["seeds"]:
        seed_dir = run_root / f"seed_{seed}"
        # Resume: a seed with a saved checkpoint + metrics is complete; skip it.
        if (seed_dir / "q_network.pt").exists() and (seed_dir / "metrics.json").exists():
            row = json.loads((seed_dir / "metrics.json").read_text())
            seed_rows.append(row)
            print(f"\n=== seed {seed}: found checkpoint, skipping (test R={row['test']['mean_reward']:.3f}) ===")
            continue
        print(f"\n=== training seed {seed} ===")
        q_net, history, elapsed, final_eps = train_one_seed(
            cfg, seed, train_states, train_labels, val_states, val_labels, device, reward_table
        )
        seed_dir.mkdir(parents=True, exist_ok=True)
        torch.save(q_net.state_dict(), seed_dir / "q_network.pt")
        (seed_dir / "history.json").write_text(json.dumps(history, indent=2))
        val_m = evaluate_predictions(
            val_labels, predict_greedy(q_net, val_states, device), reward_table=reward_table
        )
        test_m = evaluate_predictions(
            test.labels, predict_greedy(q_net, test_states, device), reward_table=reward_table
        )
        row = {"seed": seed, "wall_clock_sec": elapsed, "final_epsilon": final_eps, "val": val_m, "test": test_m}
        (seed_dir / "metrics.json").write_text(json.dumps(row, indent=2))
        seed_rows.append(row)
        print(
            f"seed={seed} {elapsed/60:.1f} min | test R={test_m['mean_reward']:.3f} "
            f"bacc={test_m['balanced_accuracy']:.3f} mism={test_m['malignant_mismanagement']:.3f} "
            f"refer={test_m.get('refer_rate', 0):.3f}"
        )

    # Sanity gate (one-sided): DQN val R ≥ E[R] val R − margin AND mean action agreement ≥ threshold.
    # Note: val also selects the checkpoint, so DQN val R is optimistic vs a held-out split.
    exp_val_pred = expected_reward_predict(ham.probs[val_idx], table=reward_table[:, :7])
    exp_val = evaluate_predictions(val_labels, exp_val_pred, reward_table=reward_table)
    rl_val_summary = summarize_metrics([r["val"] for r in seed_rows])
    gate_margin = float(cfg.get("sanity_gate_margin", 0.02))
    agree_thresh = float(cfg.get("sanity_gate_agreement", 0.90))
    agreements = []
    for seed in cfg["seeds"]:
        seed_dir = run_root / f"seed_{seed}"
        q = QNetwork(
            n_features=cfg["n_features"], n_classes=cfg["n_classes"],
            n_actions=cfg["n_actions"], dropout=cfg["dropout"],
        ).to(device)
        q.load_state_dict(torch.load(seed_dir / "q_network.pt", map_location=device, weights_only=True))
        dqn_pred = predict_greedy(q, val_states, device)
        agreements.append(float(np.mean(dqn_pred == exp_val_pred)))
    mean_agreement = float(np.mean(agreements))
    dqn_val_r = float(rl_val_summary["mean_reward"]["mean"])
    exp_val_r = float(exp_val["mean_reward"])
    reward_floor = exp_val_r - gate_margin
    reward_ok = dqn_val_r >= reward_floor
    agree_ok = mean_agreement >= agree_thresh
    gate_pass = bool(reward_ok and agree_ok)

    summary = {
        "run_id": cfg["run_id"],
        "td_target": "standard_terminal_equals_r",
        "features_source": features_source,
        "loss": loss_name,
        "huber_delta": float(cfg.get("huber_delta", 1.0)) if loss_name == "huber" else None,
        "refer_reward": refer_reward if use_refer else None,
        "cnn_val": evaluate_classifier(ham.probs[val_idx], val_labels),
        "cnn_test": evaluate_classifier(test.probs, test.labels),
        "rl_test_summary": summarize_metrics([r["test"] for r in seed_rows]),
        "rl_val_summary": rl_val_summary,
        "sanity_gate": {
            "rule": "one_sided_dqn_R_ge_ER_minus_margin_and_agreement",
            "note": "DQN val R is optimistic: the same val split selects the checkpoint.",
            "expected_reward_val_mean_reward": exp_val_r,
            "expected_reward_val_mel": exp_val["mel_sensitivity"],
            "dqn_val_mean_reward_mean": dqn_val_r,
            "dqn_val_mel_mean": rl_val_summary["mel_sensitivity"]["mean"],
            "reward_floor": reward_floor,
            "dqn_minus_er": dqn_val_r - exp_val_r,
            "margin": gate_margin,
            "reward_pass": reward_ok,
            "action_agreement_per_seed": agreements,
            "action_agreement_mean": mean_agreement,
            "agreement_threshold": agree_thresh,
            "agreement_pass": agree_ok,
            "pass": gate_pass,
        },
        "seeds": seed_rows,
        "hardware": {"platform": platform.platform(), "device": str(device)},
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY (test) ===")
    for k, v in summary["rl_test_summary"].items():
        print(f"{k}: {v['mean']:.4f} ± {v['std']:.4f}")
    print(
        f"SANITY GATE: DQN val R {dqn_val_r:.3f} ≥ E[R]−{gate_margin}={reward_floor:.3f} "
        f"({'ok' if reward_ok else 'FAIL'}) | agreement={mean_agreement:.3f}≥{agree_thresh} "
        f"({'ok' if agree_ok else 'FAIL'}) | MEL DQN={rl_val_summary['mel_sensitivity']['mean']:.3f} "
        f"vs E[R]={exp_val['mel_sensitivity']:.3f} → {'PASS' if gate_pass else 'FAIL'}"
    )
    if bool(cfg.get("stop_on_gate_fail", False)) and not gate_pass:
        raise SystemExit(
            f"Sanity gate FAILED for {cfg['run_id']}: stop_on_gate_fail=true. "
            "See summary.json sanity_gate."
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_onestep_dqn_v2.py configs/....yaml")
        sys.exit(1)
    main(sys.argv[1])
