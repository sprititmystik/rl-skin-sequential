#!/usr/bin/env python3
"""Phase 4b: Double DQN on SequentialDiagnosisEnv (action-masked)."""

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

from src.agents.double_dqn import (
    SeqReplayBuffer,
    select_action_masked,
    train_double_dqn_step,
)
from src.agents.dqn import QNetwork
from src.baselines.expected_cost import expected_reward_predict
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.data.metadata_features import MetadataEncoder
from src.envs.sequential_diagnosis import (
    ACT_REFER,
    ACT_REQUEST_META,
    ACT_REQUEST_UNC,
    N_ACTIONS,
    N_DIAG,
    SequentialDiagnosisEnv,
)
from src.rewards import DIAGNOSIS_REWARD_TABLE

T7 = DIAGNOSIS_REWARD_TABLE


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def rollout_metrics(env: SequentialDiagnosisEnv, q_net: QNetwork, indices: np.ndarray, device, greedy=True):
    """Greedy (ε=0) rollout over fixed lesion indices; return aggregate metrics."""
    from src.evaluation.metrics import evaluate_predictions
    from src.rewards import reward_table_with_refer

    q_net.eval()
    table_r, costs, meta_req, unc_req = [], [], [], []
    preds = []
    for idx in indices:
        obs, info = env.reset(options={"index": int(idx)})
        label = int(info["label"])
        ep_cost = 0.0
        did_meta = did_unc = False
        pred = None
        done = False
        while not done:
            mask = env.action_masks()
            a = select_action_masked(q_net, obs, 0.0 if greedy else 0.05, mask, device)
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
    m = evaluate_predictions(labels, preds, reward_table=reward_table_with_refer(env.refer_reward))
    m = dict(m)
    m["mean_info_cost"] = float(np.mean(costs))
    m["mean_net_reward"] = float(np.mean(table_r) - np.mean(costs))
    m["metadata_request_rate"] = float(np.mean(meta_req))
    m["uncertainty_request_rate"] = float(np.mean(unc_req))
    m["mean_table_reward_raw"] = float(np.mean(table_r))
    return m


def train_one_seed(cfg, seed, env_train, env_val, val_idx, device, seed_dir: Path):
    set_seed(seed)
    obs_dim = env_train.obs_dim
    d_meta = env_train.d_meta
    q = QNetwork(n_features=obs_dim, n_classes=0, n_actions=N_ACTIONS, dropout=cfg["dropout"]).to(device)
    tgt = QNetwork(n_features=obs_dim, n_classes=0, n_actions=N_ACTIONS, dropout=cfg["dropout"]).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["learning_rate"])
    buf = SeqReplayBuffer(cfg["replay_capacity"])

    eps = float(cfg["epsilon_start"])
    eps_min = float(cfg["epsilon_min"])
    eps_decay = float(cfg["epsilon_decay_frames"])
    eps_interval = eps - eps_min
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

    # Resume from latest mid-seed checkpoint if present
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
        if best_state is not None:
            best_state = {k: v.cpu() if torch.is_tensor(v) else v for k, v in best_state.items()}
        print(f"seed={seed}: resume from episode {start_ep} ({ckpts[-1].name})")

    for ep in range(start_ep, cfg["n_episodes"]):
        obs, _ = env_train.reset()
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
                    q, tgt, opt, buf, cfg["batch_size"], cfg["gamma"], device, d_meta, env_train.max_steps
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
                    f"meta_req={vm['metadata_request_rate']:.3f} refer={vm['refer_rate']:.3f} eps={eps:.3f}"
                )
        history.append(row)

        if (ep + 1) % ckpt_every == 0:
            torch.save(
                {
                    "episode": ep,
                    "frame": frame,
                    "epsilon": eps,
                    "q": q.state_dict(),
                    "tgt": tgt.state_dict(),
                    "opt": opt.state_dict(),
                    "best": list(best) if best is not None else None,
                    "best_state": best_state,
                },
                seed_dir / f"checkpoint_ep{ep+1}.pt",
            )
            hist_val = [h for h in history if "val_mean_net_reward" in h]
            hist_path.write_text(json.dumps(hist_val, indent=2))

    if best_state is not None:
        q.load_state_dict(best_state)
    return q, history, time.time() - t0, float(eps)


def always_request_net_r(env_val, val_idx, info_cost):
    """Oracle-style always-meta then E[R] on probs||meta is approximated by: force meta then diagnose argmax E[R] on probs only
    (true always-b needs fused b). Use fused b if available for gate."""
    fused_path = ROOT / "features/oof_prior/ham_fused/bundle.npz"
    if fused_path.exists():
        z = np.load(fused_path)
        # map image ids
        ham = load_oof_bundle("ham", source="oof_prior")
        id_to_i = {iid: i for i, iid in enumerate(ham.image_ids.astype(str))}
        # val_idx are indices into ham arrays which match fused order
        pb = z["probs_b"][val_idx]
        y = z["labels"][val_idx]
        pred = expected_reward_predict(pb, T7)
        from src.evaluation.metrics import mean_table_reward

        return float(mean_table_reward(y, pred, table=T7) - info_cost)
    return None


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    device = resolve_device(cfg.get("device", "mps"))
    info_cost = float(cfg["info_cost"])
    state_mode = str(cfg.get("state_mode", "raw_meta"))
    print(f"device={device} info_cost={info_cost} state_mode={state_mode}")

    ham = load_oof_bundle("ham", source="oof_prior")
    train_idx, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, cfg["val_fraction"], cfg["split_seed"])
    train_idx = np.asarray(train_idx)
    val_idx = np.asarray(val_idx)

    probs_b = None
    enc = None
    if state_mode == "fused":
        fused = np.load(ROOT / "features/oof_prior/ham_fused/bundle.npz")
        assert np.array_equal(ham.image_ids.astype(str), fused["image_ids"].astype(str))
        probs_a = fused["probs_a"].astype(np.float32)
        probs_b = fused["probs_b"].astype(np.float32)
        meta_all = np.zeros((len(ham.labels), 0), dtype=np.float32)
        enc_n_features = 0
    else:
        enc = MetadataEncoder.fit(ham.meta.iloc[train_idx])
        meta_all = enc.transform(ham.meta)
        probs_a = ham.probs
        enc_n_features = enc.n_features

    env_kwargs = dict(
        info_cost=info_cost,
        max_steps=cfg.get("max_steps", 3),
        refer_reward=cfg.get("refer_reward", -1.0),
        state_mode=state_mode,
        probs_b=probs_b,
    )
    env_train = SequentialDiagnosisEnv(
        probs_a, ham.labels, meta_all, ham.pred_entropy, ham.mutual_info, seed=0, **env_kwargs
    )
    _orig_reset = env_train.reset

    def reset_train(*, seed=None, options=None):
        if options is None:
            options = {}
        if "index" not in options:
            options = {**options, "index": int(np.random.choice(train_idx))}
        return _orig_reset(seed=seed, options=options)

    env_train.reset = reset_train  # type: ignore
    env_val = SequentialDiagnosisEnv(
        probs_a, ham.labels, meta_all, ham.pred_entropy, ham.mutual_info, seed=1, **env_kwargs
    )

    run_root = ROOT / "results" / "raw" / cfg["run_id"]
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "config.yaml").write_text(Path(config_path).read_text())

    always_r = always_request_net_r(env_val, val_idx, info_cost)
    # one-step probs-only DQN reference for c=2 gate (Phase 3d val mean R if available)
    from src.evaluation.metrics import mean_table_reward

    po_summary = ROOT / "results/raw/phase3d_prior_mse_probs_only/summary.json"
    if po_summary.exists():
        onestep_r = float(json.loads(po_summary.read_text())["rl_val_summary"]["mean_reward"]["mean"])
    else:
        onestep_r = float(
            mean_table_reward(ham.labels[val_idx], expected_reward_predict(ham.probs[val_idx], T7), table=T7)
        )

    seed_rows = []
    for seed in cfg["seeds"]:
        seed_dir = run_root / f"seed_{seed}"
        if (seed_dir / "q_network.pt").exists() and (seed_dir / "metrics.json").exists():
            row = json.loads((seed_dir / "metrics.json").read_text())
            seed_rows.append(row)
            print(f"=== seed {seed}: resume skip ===")
            continue
        print(f"\n=== training seed {seed} c={info_cost} ===")
        seed_dir.mkdir(parents=True, exist_ok=True)
        q, history, elapsed, final_eps = train_one_seed(
            cfg, seed, env_train, env_val, val_idx, device, seed_dir
        )
        torch.save(q.state_dict(), seed_dir / "q_network.pt")
        hist_val = [h for h in history if "val_mean_net_reward" in h]
        (seed_dir / "history.json").write_text(json.dumps(hist_val, indent=2))
        val_m = rollout_metrics(env_val, q, val_idx, device)
        row = {"seed": seed, "wall_clock_sec": elapsed, "final_epsilon": final_eps, "val": val_m}
        (seed_dir / "metrics.json").write_text(json.dumps(row, indent=2))
        seed_rows.append(row)
        print(
            f"seed={seed} {elapsed/60:.1f} min | val netR={val_m['mean_net_reward']:.3f} "
            f"meta={val_m['metadata_request_rate']:.3f} unc={val_m['uncertainty_request_rate']:.3f} "
            f"refer={val_m['refer_rate']:.3f}"
        )

    # summaries + gates
    net_rs = [r["val"]["mean_net_reward"] for r in seed_rows]
    meta_rs = [r["val"]["metadata_request_rate"] for r in seed_rows]
    mean_net = float(np.mean(net_rs))
    mean_meta = float(np.mean(meta_rs))
    gates = {}
    if abs(info_cost) < 1e-12:
        # Request-rate ≥0.9 was a mis-spec (indifference at c=0); reward criterion only.
        gates["rule"] = "c0_netR_ge_always_minus_0.02_only"
        gates["c0_netR_ge_always_minus_0.02"] = (always_r is None) or (mean_net >= always_r - 0.02)
        gates["always_request_net_r"] = always_r
        gates["val_metadata_request_rate_mean"] = mean_meta
        gates["pass"] = bool(gates["c0_netR_ge_always_minus_0.02"])
        gates["note"] = "At c=0, Q(request)≈Q(diagnose) when metadata does not change the decision."
    elif info_cost >= 1.5:
        gates["c2_meta_req_le_0.05"] = mean_meta <= 0.05
        gates["c2_R_within_0.02_of_onestep"] = abs(mean_net - onestep_r) <= 0.02 or abs(
            float(np.mean([r["val"]["mean_table_reward_raw"] for r in seed_rows])) - onestep_r
        ) <= 0.02
        # compare table R (without heavy cost) to one-step
        table_rs = [r["val"]["mean_table_reward_raw"] for r in seed_rows]
        gates["onestep_er_val_r"] = onestep_r
        gates["dqn_table_r_mean"] = float(np.mean(table_rs))
        gates["c2_R_within_0.02_of_onestep"] = abs(float(np.mean(table_rs)) - onestep_r) <= 0.02
        gates["pass"] = bool(gates["c2_meta_req_le_0.05"] and gates["c2_R_within_0.02_of_onestep"])
    else:
        gates["pass"] = True
        gates["note"] = "no hard gate for mid costs"

    summary = {
        "run_id": cfg["run_id"],
        "info_cost": info_cost,
        "val_net_reward_mean": mean_net,
        "val_metadata_request_rate_mean": mean_meta,
        "sanity_gate": gates,
        "seeds": seed_rows,
        "hardware": {"platform": platform.platform(), "device": str(device)},
        "state_mode": state_mode,
        "encoder_n_features": enc_n_features,
        "obs_dim": env_train.obs_dim,
    }
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SANITY", gates)
    if bool(cfg.get("stop_on_gate_fail", False)) and not gates.get("pass", True):
        raise SystemExit(f"Sanity gate FAILED for {cfg['run_id']}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/train_sequential_dqn.py configs/....yaml")
        sys.exit(1)
    main(sys.argv[1])
