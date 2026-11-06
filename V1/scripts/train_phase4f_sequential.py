#!/usr/bin/env python3
"""Phase 4f: fused-state sequential DDQN with domain randomisation and/or residual Q."""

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

from src.agents.double_dqn import SeqReplayBuffer, select_action_masked, train_double_dqn_step
from src.agents.dqn import QNetwork, ResidualQNetwork
from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.envs.sequential_diagnosis import ACT_REFER, N_ACTIONS, SequentialDiagnosisEnv
from src.rewards import DIAGNOSIS_REWARD_TABLE

T7 = DIAGNOSIS_REWARD_TABLE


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
def rollout_metrics(env, q_net, indices, device):
    from src.evaluation.metrics import evaluate_predictions
    from src.rewards import reward_table_with_refer
    from src.envs.sequential_diagnosis import ACT_REQUEST_META, ACT_REQUEST_UNC, N_DIAG

    q_net.eval()
    table_r, costs, meta_req, unc_req, preds = [], [], [], [], []
    for idx in indices:
        obs, info = env.reset(options={"index": int(idx)})
        label = int(info["label"])
        ep_cost = 0.0
        did_meta = did_unc = False
        pred = None
        done = False
        while not done:
            mask = env.action_masks()
            a = select_action_masked(q_net, obs, 0.0, mask, device)
            obs, r, done, _, _ = env.step(a)
            if a == ACT_REQUEST_META:
                did_meta = True
                ep_cost += env.info_cost
            elif a == ACT_REQUEST_UNC:
                did_unc = True
                ep_cost += env.info_cost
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
    preds = np.asarray(preds, dtype=np.int64)
    labels = env.labels[indices]
    m = dict(evaluate_predictions(labels, preds, reward_table=reward_table_with_refer(env.refer_reward)))
    m["mean_info_cost"] = float(np.mean(costs))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def make_q(cfg, obs_dim, device):
    drop = float(cfg["dropout"])
    if cfg.get("residual_q", False):
        return ResidualQNetwork(obs_dim, 0, N_ACTIONS, drop, reward_table=T7, n_diag=7).to(device)
    return QNetwork(obs_dim, 0, N_ACTIONS, drop).to(device)


def train_one_seed(cfg, seed, env_train, env_val, val_idx, train_idx, pi_ham, class_to_idxs, device, seed_dir: Path):
    set_seed(seed)
    obs_dim = env_train.obs_dim
    d_meta = env_train.d_meta
    residual_lambda = float(cfg.get("residual_lambda", 0.0)) if cfg.get("residual_q") else 0.0
    domain_rand = bool(cfg.get("domain_randomise", False))
    alpha = float(cfg.get("dirichlet_alpha", 20.0))
    t_lo, t_hi = float(cfg.get("temp_low", 0.7)), float(cfg.get("temp_high", 1.4))

    q = make_q(cfg, obs_dim, device)
    tgt = make_q(cfg, obs_dim, device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["learning_rate"])
    buf = SeqReplayBuffer(cfg["replay_capacity"])

    eps = float(cfg["epsilon_start"])
    eps_min = float(cfg["epsilon_min"])
    eps_interval = eps - eps_min
    eps_decay = float(cfg["epsilon_decay_frames"])
    frame = 0
    start_ep = 0
    best = None
    best_state = None
    history = []
    t0 = time.time()
    val_every = int(cfg.get("val_every", 2000))
    target_every = int(cfg.get("target_update_every", 2000))
    ckpt_every = int(cfg.get("checkpoint_every", 10000))
    seed_dir.mkdir(parents=True, exist_ok=True)
    hist_path = seed_dir / "history_partial.json"
    if hist_path.exists():
        history = json.loads(hist_path.read_text())
    ckpts = sorted(seed_dir.glob("checkpoint_ep*.pt"), key=lambda p: int(p.stem.split("ep")[1]))
    if ckpts:
        state = torch.load(ckpts[-1], map_location=device, weights_only=False)
        q.load_state_dict(state["q"])
        tgt.load_state_dict(state["tgt"])
        opt.load_state_dict(state["opt"])
        start_ep = int(state["episode"]) + 1
        frame = int(state["frame"])
        eps = float(state["epsilon"])
        best = tuple(state["best"]) if state.get("best") is not None else None
        best_state = state.get("best_state")
        print(f"seed={seed}: resume from episode {start_ep}")

    for ep in range(start_ep, cfg["n_episodes"]):
        options = {}
        if domain_rand:
            w = np.random.dirichlet(alpha * pi_ham).astype(np.float64)
            T = float(np.random.uniform(t_lo, t_hi))
            cls = int(np.random.choice(7, p=w / w.sum()))
            pool = class_to_idxs[cls]
            idx = int(np.random.choice(pool))
            pa = reweight_probs(env_train.probs[idx], w, pi_ham, T)
            pb = reweight_probs(env_train.probs_b[idx], w, pi_ham, T)
            options = {"index": idx, "pa_override": pa, "pb_override": pb}
        else:
            options = {"index": int(np.random.choice(train_idx))}

        obs, _ = env_train.reset(options=options)
        done = False
        ep_r = 0.0
        while not done:
            frame += 1
            mask = env_train.action_masks()
            if frame < cfg["warmup_random_frames"] or np.random.rand() < eps:
                legal = np.flatnonzero(mask)
                a = int(np.random.choice(legal)) if len(legal) else ACT_REFER
            else:
                a = select_action_masked(q, obs, 0.0, mask, device)
            eps = max(eps_min, eps - eps_interval / eps_decay)
            next_obs, r, done, _, _ = env_train.step(a)
            buf.push(obs, a, r, next_obs, done)
            obs = next_obs
            ep_r += r
            if frame % cfg["update_every"] == 0 and len(buf) > cfg["min_replay_before_train"]:
                train_double_dqn_step(
                    q, tgt, opt, buf, cfg["batch_size"], cfg["gamma"], device, d_meta, env_train.max_steps,
                    residual_lambda=residual_lambda,
                )
            if frame % target_every == 0:
                tgt.load_state_dict(q.state_dict())

        row = {"episode": ep, "train_episode_reward": ep_r, "epsilon": eps, "frame": frame}
        if (ep + 1) % val_every == 0 or ep == cfg["n_episodes"] - 1:
            vm = rollout_metrics(env_val, q, val_idx, device)
            q.train()
            row.update({f"val_{k}": vm[k] for k in ("mean_net_reward", "mean_reward", "metadata_request_rate", "refer_rate", "mel_sensitivity")})
            score = (vm["mean_net_reward"], vm["mean_reward"])
            if best is None or score > best:
                best = score
                best_state = deepcopy(q.state_dict())
            if (ep + 1) % max(val_every, 5000) == 0:
                print(
                    f"seed={seed} ep={ep+1}/{cfg['n_episodes']} netR={vm['mean_net_reward']:.3f} "
                    f"meta={vm['metadata_request_rate']:.3f} eps={eps:.3f}"
                )
        history.append(row)
        if (ep + 1) % ckpt_every == 0:
            torch.save(
                {"episode": ep, "frame": frame, "epsilon": eps, "q": q.state_dict(), "tgt": tgt.state_dict(),
                 "opt": opt.state_dict(), "best": list(best) if best else None, "best_state": best_state},
                seed_dir / f"checkpoint_ep{ep+1}.pt",
            )
            hist_path.write_text(json.dumps([h for h in history if "val_mean_net_reward" in h], indent=2))

    if best_state is not None:
        q.load_state_dict(best_state)
    return q, history, time.time() - t0, float(eps)


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    device = resolve_device(cfg.get("device", "mps"))
    info_cost = float(cfg["info_cost"])
    print(
        f"device={device} c={info_cost} arm={cfg.get('arm')} "
        f"domain_rand={cfg.get('domain_randomise')} residual={cfg.get('residual_q')} λ={cfg.get('residual_lambda')}"
    )

    ham = load_oof_bundle("ham", source="oof_prior")
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, cfg["val_fraction"], cfg["split_seed"])
    train_idx = np.asarray(train_idx)
    val_idx = np.asarray(val_idx)
    fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
    assert np.array_equal(ham.image_ids.astype(str), fused["image_ids"].astype(str))
    probs_a = fused["probs_a"].astype(np.float32)
    probs_b = fused["probs_b"].astype(np.float32)
    meta_all = np.zeros((len(ham.labels), 0), dtype=np.float32)

    pi_ham = np.bincount(ham.labels[train_idx], minlength=7).astype(np.float64)
    pi_ham = pi_ham / pi_ham.sum()
    class_to_idxs = [train_idx[ham.labels[train_idx] == c] for c in range(7)]
    for c in range(7):
        if len(class_to_idxs[c]) == 0:
            class_to_idxs[c] = train_idx  # fallback

    env_kwargs = dict(
        info_cost=info_cost, max_steps=cfg.get("max_steps", 3), refer_reward=cfg.get("refer_reward", -1.0),
        state_mode="fused", probs_b=probs_b,
    )
    env_train = SequentialDiagnosisEnv(probs_a, ham.labels, meta_all, ham.pred_entropy, ham.mutual_info, seed=0, **env_kwargs)
    env_val = SequentialDiagnosisEnv(probs_a, ham.labels, meta_all, ham.pred_entropy, ham.mutual_info, seed=1, **env_kwargs)

    run_root = ROOT / "results" / "raw" / cfg["run_id"]
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "config.yaml").write_text(Path(config_path).read_text())

    # λ selection on seed 0 when candidates listed
    chosen_lambda = cfg.get("residual_lambda")
    cands = cfg.get("residual_lambda_candidates")
    if cfg.get("residual_q") and cands:
        probe_scores = {}
        for lam in cands:
            probe_dir = run_root / f"lambda_probe_{lam}" / "seed_0"
            probe_cfg = {**cfg, "residual_lambda": float(lam), "seeds": [0]}
            if (probe_dir / "metrics.json").exists():
                probe_scores[float(lam)] = float(json.loads((probe_dir / "metrics.json").read_text())["val"]["mean_net_reward"])
                print(f"λ={lam}: resume probe netR={probe_scores[float(lam)]:.3f}")
                continue
            print(f"\n=== λ probe seed=0 λ={lam} ===")
            q, history, elapsed, final_eps = train_one_seed(
                probe_cfg, 0, env_train, env_val, val_idx, train_idx, pi_ham, class_to_idxs, device, probe_dir
            )
            torch.save(q.state_dict(), probe_dir / "q_network.pt")
            val_m = rollout_metrics(env_val, q, val_idx, device)
            (probe_dir / "metrics.json").write_text(
                json.dumps({"seed": 0, "wall_clock_sec": elapsed, "final_epsilon": final_eps, "val": val_m, "residual_lambda": float(lam)}, indent=2)
            )
            probe_scores[float(lam)] = float(val_m["mean_net_reward"])
            print(f"λ={lam}: val netR={val_m['mean_net_reward']:.3f}")
        chosen_lambda = max(probe_scores, key=probe_scores.get)
        cfg = {**cfg, "residual_lambda": float(chosen_lambda)}
        print(f"Chose λ={chosen_lambda} on HAM val (scores={probe_scores})")
        (run_root / "lambda_choice.json").write_text(json.dumps({"scores": probe_scores, "chosen": chosen_lambda}, indent=2))

    seed_rows = []
    for seed in cfg["seeds"]:
        seed_dir = run_root / f"seed_{seed}"
        if (seed_dir / "q_network.pt").exists() and (seed_dir / "metrics.json").exists():
            seed_rows.append(json.loads((seed_dir / "metrics.json").read_text()))
            print(f"=== seed {seed}: resume skip ===")
            continue
        # Reuse λ-probe seed_0 checkpoint if it matches chosen λ
        if (
            seed == 0
            and chosen_lambda is not None
            and cands
            and (run_root / f"lambda_probe_{chosen_lambda}" / "seed_0" / "q_network.pt").exists()
        ):
            src = run_root / f"lambda_probe_{chosen_lambda}" / "seed_0"
            seed_dir.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copy(src / "q_network.pt", seed_dir / "q_network.pt")
            shutil.copy(src / "metrics.json", seed_dir / "metrics.json")
            row = json.loads((seed_dir / "metrics.json").read_text())
            seed_rows.append(row)
            print(f"=== seed 0: copied from λ={chosen_lambda} probe ===")
            continue
        print(f"\n=== training seed {seed} ===")
        q, history, elapsed, final_eps = train_one_seed(
            cfg, seed, env_train, env_val, val_idx, train_idx, pi_ham, class_to_idxs, device, seed_dir
        )
        torch.save(q.state_dict(), seed_dir / "q_network.pt")
        (seed_dir / "history.json").write_text(
            json.dumps([h for h in history if "val_mean_net_reward" in h], indent=2)
        )
        val_m = rollout_metrics(env_val, q, val_idx, device)
        row = {"seed": seed, "wall_clock_sec": elapsed, "final_epsilon": final_eps, "val": val_m}
        (seed_dir / "metrics.json").write_text(json.dumps(row, indent=2))
        seed_rows.append(row)
        print(
            f"seed={seed} {elapsed/60:.1f} min | val netR={val_m['mean_net_reward']:.3f} "
            f"meta={val_m['metadata_request_rate']:.3f}"
        )

    net_rs = [r["val"]["mean_net_reward"] for r in seed_rows]
    meta_rs = [r["val"]["metadata_request_rate"] for r in seed_rows]
    summary = {
        "run_id": cfg["run_id"],
        "arm": cfg.get("arm"),
        "info_cost": info_cost,
        "domain_randomise": bool(cfg.get("domain_randomise", False)),
        "residual_q": bool(cfg.get("residual_q", False)),
        "residual_lambda": cfg.get("residual_lambda"),
        "val_net_reward_mean": float(np.mean(net_rs)),
        "val_metadata_request_rate_mean": float(np.mean(meta_rs)),
        "seeds": seed_rows,
        "hardware": {"platform": platform.platform(), "device": str(device)},
        "obs_dim": env_train.obs_dim,
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", {k: summary[k] for k in ("run_id", "val_net_reward_mean", "val_metadata_request_rate_mean", "residual_lambda")})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_phase4f_sequential.py configs/....yaml")
        sys.exit(1)
    main(sys.argv[1])
