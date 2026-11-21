#!/usr/bin/env python3
"""Phase 6 Idea A: residual Q on L5 one-step setting.

λ ∈ {0.1, 1.0} chosen on HAM val (seed 0 probes). Then seeds 1–2.
ISIC once after freeze: report R, mism, E[R] agreement, mean |g|.
Agreement ≥ 0.98 → collapsed to analytic rule (not a success).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import QNetwork, ReplayBuffer, ResidualQNetwork, select_action, train_dqn_step_standard
from src.baselines.expected_cost import expected_reward_predict
from src.cnn.calibration import class_prior, prior_correct
from src.data.ham_features import lesion_level_split, load_ham_skin_rl_bundle, load_isic_test_bundle
from src.envs.diagnosis_onestep import OneStepDiagnosisEnv
from src.evaluation.metrics import evaluate_predictions, summarize_metrics
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE

ISIC_RESCALE = 10015.0 / 5000.0
L5_ISIC_R = 0.6585042953491211
L5_ISIC_MISM = 0.08859934853420195
L5_VAL_MISM = 0.1075794621026895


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


@torch.no_grad()
def residual_diagnostics(q_net: ResidualQNetwork, states, probs, device, batch=256):
    """Action agreement with E[R] and mean |g| on diagnose heads."""
    er_pred = expected_reward_predict(probs, DIAGNOSIS_REWARD_TABLE)
    dq_pred = predict_greedy(q_net, states, device, batch=batch)
    agreement = float((dq_pred == er_pred).mean())
    abs_g = []
    q_net.eval()
    for i in range(0, len(states), batch):
        s = torch.tensor(states[i : i + batch], dtype=torch.float32, device=device)
        g = q_net.forward_g(s)[:, :7]
        abs_g.append(g.abs().mean(dim=1).cpu().numpy())
    return {
        "er_agreement": agreement,
        "mean_abs_g": float(np.mean(np.concatenate(abs_g))),
        "collapsed_to_er": bool(agreement >= 0.98),
    }


def build_states(ham, test, train_idx):
    pri = class_prior(ham.labels[train_idx])
    ham_p = prior_correct(ham.probs.astype(np.float32), pri).astype(np.float32)
    test_p = prior_correct(test.probs.astype(np.float32), pri).astype(np.float32)
    ham_s = np.concatenate([ham.features.astype(np.float32), ham_p], axis=1)
    test_s = np.concatenate([(test.features * ISIC_RESCALE).astype(np.float32), test_p], axis=1)
    return ham_s, test_s, ham_p, test_p


def make_q(cfg, device):
    return ResidualQNetwork(
        cfg["n_features"],
        cfg["n_classes"],
        cfg["n_actions"],
        cfg["dropout"],
        reward_table=DIAGNOSIS_REWARD_TABLE,
    ).to(device)


def train_one_seed(cfg, seed, train_states, train_labels, val_states, val_labels, device, residual_lambda: float):
    set_seed(seed)
    q = make_q(cfg, device)
    tgt = make_q(cfg, device)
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
    val_every = int(cfg.get("val_every", 1000))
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
                train_dqn_step_standard(
                    q,
                    tgt,
                    opt,
                    buf,
                    cfg["batch_size"],
                    cfg["gamma"],
                    device,
                    loss=cfg.get("loss", "mse"),
                    residual_lambda=residual_lambda,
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
                    f"seed={seed} λ={residual_lambda} ep={episode+1}/{cfg['n_episodes']} "
                    f"val_R={vm['mean_reward']:.3f} mism={vm['malignant_mismanagement']:.3f} eps={eps:.3f}"
                )
        history.append(row)

    if best_state is not None:
        q.load_state_dict(best_state)
    return q, history, time.time() - t0, float(eps)


def save_seed(seed_dir: Path, q, history, seed, elapsed, eps, val_m, lam):
    """Save checkpoint + HAM-val metrics only (ISIC deferred until λ frozen)."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    torch.save(q.state_dict(), seed_dir / "q_network.pt")
    hist_val = [h for h in history if "val_mean_reward" in h]
    (seed_dir / "history.json").write_text(json.dumps(hist_val, indent=2))
    row = {
        "seed": seed,
        "residual_lambda": lam,
        "wall_clock_sec": elapsed,
        "final_epsilon": eps,
        "val": val_m,
    }
    (seed_dir / "metrics.json").write_text(json.dumps(row, indent=2))
    return row


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    device = resolve_device(cfg.get("device", "mps"))
    print(f"device={device} Idea A residual-Q on L5")

    ham = load_ham_skin_rl_bundle()
    test = load_isic_test_bundle()
    train_idx, val_idx = lesion_level_split(
        ham.lesion_ids, ham.labels, cfg["val_fraction"], cfg["split_seed"]
    )
    ham_s, test_s, ham_p, test_p = build_states(ham, test, train_idx)
    train_states, train_labels = ham_s[train_idx], ham.labels[train_idx]
    val_states, val_labels = ham_s[val_idx], ham.labels[val_idx]

    run_root = ROOT / "results" / "raw" / cfg["run_id"]
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "config.yaml").write_text(Path(config_path).read_text())

    candidates = [float(x) for x in cfg.get("residual_lambda_candidates", [0.1, 1.0])]
    ceiling = L5_VAL_MISM + float(cfg.get("l5_val_mism_ceiling_delta", 0.02))
    chosen = cfg.get("residual_lambda")
    probe_scores = {}

    if chosen is None:
        for lam in candidates:
            probe_dir = run_root / f"lambda_probe_{lam}" / "seed_0"
            metrics_path = probe_dir / "metrics.json"
            if metrics_path.exists() and (probe_dir / "q_network.pt").exists():
                row = json.loads(metrics_path.read_text())
                probe_scores[lam] = row["val"]["mean_reward"]
                print(f"λ={lam}: resume probe val_R={probe_scores[lam]:.4f}")
                continue
            print(f"\n=== λ probe seed=0 λ={lam} ===")
            q, history, elapsed, eps = train_one_seed(
                cfg, 0, train_states, train_labels, val_states, val_labels, device, lam
            )
            val_m = evaluate_predictions(
                val_labels, predict_greedy(q, val_states, device), reward_table=DIAGNOSIS_REWARD_TABLE
            )
            save_seed(probe_dir, q, history, 0, elapsed, eps, val_m, lam)
            probe_scores[lam] = val_m["mean_reward"]
            print(f"λ={lam}: val_R={val_m['mean_reward']:.4f} mism={val_m['malignant_mismanagement']:.4f}")

        # choose λ: max val R among those with mism ≤ ceiling; else max val R
        eligible = {
            lam: sc
            for lam, sc in probe_scores.items()
            if json.loads((run_root / f"lambda_probe_{lam}" / "seed_0" / "metrics.json").read_text())["val"][
                "malignant_mismanagement"
            ]
            <= ceiling
        }
        pool = eligible if eligible else probe_scores
        chosen = max(pool, key=pool.get)
        (run_root / "lambda_choice.json").write_text(
            json.dumps(
                {
                    "scores": probe_scores,
                    "eligible": list(eligible.keys()),
                    "chosen": chosen,
                    "val_mism_ceiling": ceiling,
                },
                indent=2,
            )
        )
        print(f"Chose λ={chosen} on HAM val (scores={probe_scores}, eligible={list(eligible.keys())})")
    else:
        chosen = float(chosen)
        print(f"Using frozen λ={chosen}")

    seed_rows = []
    for seed in cfg["seeds"]:
        seed_dir = run_root / f"seed_{seed}"
        if (seed_dir / "q_network.pt").exists() and (seed_dir / "metrics.json").exists():
            seed_rows.append(json.loads((seed_dir / "metrics.json").read_text()))
            print(f"=== seed {seed}: resume skip ===")
            continue
        if (
            seed == 0
            and (run_root / f"lambda_probe_{chosen}" / "seed_0" / "q_network.pt").exists()
        ):
            src = run_root / f"lambda_probe_{chosen}" / "seed_0"
            seed_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(src / "q_network.pt", seed_dir / "q_network.pt")
            shutil.copy(src / "metrics.json", seed_dir / "metrics.json")
            if (src / "history.json").exists():
                shutil.copy(src / "history.json", seed_dir / "history.json")
            row = json.loads((seed_dir / "metrics.json").read_text())
            seed_rows.append(row)
            print(f"=== seed 0: copied from λ={chosen} probe ===")
            continue
        print(f"\n=== training seed {seed} λ={chosen} ===")
        q, history, elapsed, eps = train_one_seed(
            cfg, seed, train_states, train_labels, val_states, val_labels, device, float(chosen)
        )
        val_m = evaluate_predictions(
            val_labels, predict_greedy(q, val_states, device), reward_table=DIAGNOSIS_REWARD_TABLE
        )
        row = save_seed(seed_dir, q, history, seed, elapsed, eps, val_m, float(chosen))
        seed_rows.append(row)
        print(f"seed={seed} {elapsed/60:.1f} min | val_R={val_m['mean_reward']:.3f}")

    # Official ISIC once after λ + seeds frozen
    print("\n=== official ISIC eval (once) ===")
    isic_rows = []
    agreements, abs_gs = [], []
    for seed in cfg["seeds"]:
        sd = run_root / f"seed_{seed}"
        q = make_q(cfg, device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        pred = predict_greedy(q, test_s, device)
        m = evaluate_predictions(test.labels, pred, reward_table=DIAGNOSIS_REWARD_TABLE)
        diag = residual_diagnostics(q, test_s, test_p, device)
        isic_rows.append(m)
        agreements.append(diag["er_agreement"])
        abs_gs.append(diag["mean_abs_g"])
        met = json.loads((sd / "metrics.json").read_text())
        met["test"] = m
        met["isic_diagnostics"] = diag
        (sd / "metrics.json").write_text(json.dumps(met, indent=2))
        print(f"seed={seed} ISIC R={m['mean_reward']:.3f} agree={diag['er_agreement']:.3f} |g|={diag['mean_abs_g']:.4f}")

    er = evaluate_predictions(
        test.labels, expected_reward_predict(test_p, DIAGNOSIS_REWARD_TABLE), reward_table=DIAGNOSIS_REWARD_TABLE
    )
    summ = summarize_metrics(isic_rows)
    mean_r = summ["mean_reward"]["mean"]
    mean_mism = summ["malignant_mismanagement"]["mean"]
    mean_agree = float(np.mean(agreements))
    mean_g = float(np.mean(abs_gs))
    collapsed = bool(mean_agree >= 0.98)
    success = bool(
        (mean_r >= L5_ISIC_R + 0.02 or mean_r >= er["mean_reward"] - 0.02)
        and mean_mism <= L5_ISIC_MISM + 0.01
        and not collapsed
    )
    val_summ = summarize_metrics([r["val"] for r in seed_rows])
    ham_pass = bool(val_summ["malignant_mismanagement"]["mean"] <= ceiling)

    summary = {
        "run_id": cfg["run_id"],
        "idea": "A",
        "residual_lambda": chosen,
        "probe_scores": probe_scores,
        "ham_val_summary": val_summ,
        "ham_val_gate_pass": ham_pass,
        "isic_summary": summ,
        "expected_reward_test": er,
        "isic_er_agreement_mean": mean_agree,
        "isic_mean_abs_g": mean_g,
        "collapsed_to_er": collapsed,
        "success_prereg": success,
        "thresholds": {
            "L5_R": L5_ISIC_R,
            "L5_mism": L5_ISIC_MISM,
            "ER_R": float(er["mean_reward"]),
            "agreement_collapse": 0.98,
        },
        "seeds": [json.loads((run_root / f"seed_{s}" / "metrics.json").read_text()) for s in cfg["seeds"]],
        "class_names": CLASS_NAMES,
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"SUMMARY Idea A λ={chosen} ISIC R={mean_r:.3f}±{summ['mean_reward']['std']:.3f} "
        f"mism={mean_mism:.3f} agree={mean_agree:.3f} |g|={mean_g:.4f} "
        f"collapsed={collapsed} success={success}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_phase6_idea_a_residual.py configs/phase6_idea_a_residual_l5.yaml")
        sys.exit(1)
    main(sys.argv[1])
