#!/usr/bin/env python3
"""Phase 6 Idea E: L0 vs L5 under soft-MEL reward table (Fig.1a-derived).

3 seeds each. HAM val freezes nothing beyond seed training; ISIC once per recipe.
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

from src.agents.dqn import QNetwork, ReplayBuffer, select_action, train_dqn_step, train_dqn_step_standard
from src.baselines.expected_cost import expected_reward_predict
from src.cnn.calibration import class_prior, prior_correct
from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle
from src.envs.diagnosis_onestep import OneStepDiagnosisEnv
from src.evaluation.metrics import evaluate_predictions, summarize_metrics
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE_SOFT_MEL

TABLE = DIAGNOSIS_REWARD_TABLE_SOFT_MEL
ISIC_RESCALE = 10015.0 / 5000.0

RECIPES = {
    "L0": {
        "td_mode": "skinrl",
        "loss": "huber",
        "prior_correct_probs": False,
        "n_patients_per_episode": 100,
        "n_episodes": 150,
        "epsilon_start": 0.2,
        "epsilon_min": 0.1,
        "epsilon_decay_frames": 100000.0,
        "learning_rate": 0.025,
        "update_every": 4,
        "target_update_every": 8000,
        "warmup_random_frames": 20,
        "val_every": 1,
    },
    "L5": {
        "td_mode": "standard",
        "loss": "mse",
        "prior_correct_probs": True,
        "n_patients_per_episode": 1,
        "n_episodes": 60000,
        "epsilon_start": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay_frames": 30000,
        "learning_rate": 0.001,
        "update_every": 4,
        "target_update_every": 8000,
        "warmup_random_frames": 20,
        "val_every": 1000,
    },
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_greedy(q_net, states, device, batch=256):
    q_net.eval()
    preds = []
    for i in range(0, len(states), batch):
        s = torch.tensor(states[i : i + batch], dtype=torch.float32, device=device)
        preds.append(torch.argmax(q_net(s), dim=1).cpu().numpy())
    return np.concatenate(preds)


def build_states(ham, test, train_idx, prior):
    ham_p = ham.probs.astype(np.float32)
    test_p = test.probs.astype(np.float32)
    if prior:
        pri = class_prior(ham.labels[train_idx])
        ham_p = prior_correct(ham_p, pri).astype(np.float32)
        test_p = prior_correct(test_p, pri).astype(np.float32)
    ham_s = np.concatenate([ham.features.astype(np.float32), ham_p], 1)
    test_s = np.concatenate([(test.features * ISIC_RESCALE).astype(np.float32), test_p], 1)
    return ham_s, test_s, test_p


def train_one(recipe, seed, train_states, train_labels, val_states, val_labels, device):
    set_seed(seed)
    q = QNetwork(512, 7, 7, 0.05).to(device)
    tgt = QNetwork(512, 7, 7, 0.05).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=recipe["learning_rate"])
    buf = ReplayBuffer(10000)
    env = OneStepDiagnosisEnv(
        train_states, train_labels, n_patients=recipe["n_patients_per_episode"],
        reward_table=TABLE, balanced=True, seed=seed,
    )
    eps = float(recipe["epsilon_start"])
    eps_min = float(recipe["epsilon_min"])
    eps_interval = eps - eps_min
    eps_decay = float(recipe["epsilon_decay_frames"])
    frame = 0
    best = None
    best_state = None
    t0 = time.time()
    val_every = int(recipe["val_every"])
    for episode in range(recipe["n_episodes"]):
        state = env.reset()
        done = False
        while not done:
            frame += 1
            if frame < recipe["warmup_random_frames"] or np.random.rand() < eps:
                action = int(np.random.randint(7))
            else:
                action = select_action(q, state, 0.0, 7, device)
            eps = max(eps_min, eps - eps_interval / eps_decay)
            next_state, reward, done, _ = env.step(action)
            buf.push(state, action, reward, next_state, done)
            state = next_state
            if frame % recipe["update_every"] == 0 and len(buf) > 100:
                if recipe["td_mode"] == "skinrl":
                    train_dqn_step(q, tgt, opt, buf, 100, 0.99, device)
                else:
                    train_dqn_step_standard(q, tgt, opt, buf, 100, 0.99, device, loss=recipe["loss"])
            if frame % recipe["target_update_every"] == 0:
                tgt.load_state_dict(q.state_dict())
        if (episode + 1) % val_every == 0 or episode == recipe["n_episodes"] - 1:
            vm = evaluate_predictions(val_labels, predict_greedy(q, val_states, device), reward_table=TABLE)
            q.train()
            score = (vm["mean_reward"], -vm["malignant_mismanagement"])
            if best is None or score > best:
                best = score
                best_state = deepcopy(q.state_dict())
            if recipe["n_episodes"] >= 1000 and (episode + 1) % max(val_every, 5000) == 0:
                print(f"  ep={episode+1}/{recipe['n_episodes']} val_R={vm['mean_reward']:.3f}")
    if best_state is not None:
        q.load_state_dict(best_state)
    return q, time.time() - t0


def main() -> None:
    device = resolve_device("mps")
    out = ROOT / "results/raw/phase6_idea_e_reward_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    ham = load_ham_skin_rl_bundle()
    test = load_isic_test_bundle()
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    report = {"idea": "E", "table": "DIAGNOSIS_REWARD_TABLE_SOFT_MEL", "recipes": {}}

    for name, recipe in RECIPES.items():
        print(f"\n=== Idea E recipe {name} ===")
        ham_s, test_s, test_p = build_states(ham, test, train_idx, recipe["prior_correct_probs"])
        train_states, train_labels = ham_s[train_idx], ham.labels[train_idx]
        val_states, val_labels = ham_s[val_idx], ham.labels[val_idx]
        run = out / name
        run.mkdir(exist_ok=True)
        seed_rows = []
        for seed in [0, 1, 2]:
            sd = run / f"seed_{seed}"
            if (sd / "q_network.pt").exists() and (sd / "metrics.json").exists():
                seed_rows.append(json.loads((sd / "metrics.json").read_text()))
                print(f"seed {seed}: resume skip")
                continue
            print(f"training {name} seed={seed}")
            q, elapsed = train_one(recipe, seed, train_states, train_labels, val_states, val_labels, device)
            sd.mkdir(exist_ok=True)
            torch.save(q.state_dict(), sd / "q_network.pt")
            val_m = evaluate_predictions(val_labels, predict_greedy(q, val_states, device), reward_table=TABLE)
            row = {"seed": seed, "wall_clock_sec": elapsed, "val": val_m}
            (sd / "metrics.json").write_text(json.dumps(row, indent=2))
            seed_rows.append(row)
            print(f"seed={seed} {elapsed/60:.1f} min val_R={val_m['mean_reward']:.3f}")

        print(f"=== ISIC once for {name} ===")
        isic_rows = []
        for seed in [0, 1, 2]:
            sd = run / f"seed_{seed}"
            q = QNetwork(512, 7, 7, 0.05).to(device)
            q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
            m = evaluate_predictions(test.labels, predict_greedy(q, test_s, device), reward_table=TABLE)
            isic_rows.append(m)
            met = json.loads((sd / "metrics.json").read_text())
            met["test"] = m
            (sd / "metrics.json").write_text(json.dumps(met, indent=2))
            print(f"seed={seed} ISIC R={m['mean_reward']:.3f} mism={m['malignant_mismanagement']:.3f}")
        er = evaluate_predictions(test.labels, expected_reward_predict(test_p, TABLE), reward_table=TABLE)
        report["recipes"][name] = {
            "ham_val": summarize_metrics([r["val"] for r in seed_rows]),
            "isic": summarize_metrics(isic_rows),
            "expected_reward_test": er,
            "prior_correct_probs": recipe["prior_correct_probs"],
        }

    l0 = report["recipes"]["L0"]["isic"]
    l5 = report["recipes"]["L5"]["isic"]
    report["comparison"] = {
        "delta_R_L5_minus_L0": float(l5["mean_reward"]["mean"] - l0["mean_reward"]["mean"]),
        "delta_mism_L5_minus_L0": float(
            l5["malignant_mismanagement"]["mean"] - l0["malignant_mismanagement"]["mean"]
        ),
        "L5_R_le_ER": bool(l5["mean_reward"]["mean"] <= report["recipes"]["L5"]["expected_reward_test"]["mean_reward"]),
        "L5_mism_le_L0": bool(l5["malignant_mismanagement"]["mean"] <= l0["malignant_mismanagement"]["mean"]),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print("Wrote", out / "summary.json")
    print("COMPARISON", report["comparison"])


if __name__ == "__main__":
    main()
