#!/usr/bin/env python3
"""Phase 3e eval on oof_prior + MSE DQNs with PRIMARY = per-fold ISIC average.

Primary: evaluate on each fold's states, average metrics over 5 folds.
  DQN: for each seed, fold-average then mean±SD over seeds.
  Bootstrap: resample lesions; keep all 5 folds per lesion; fold-average then percentile CI.
Secondary: ensemble-averaged ISIC (features/oof_prior/isic_test).
Also reports whether the DQN-vs-E[R] mean-R gap shrinks under per-fold states.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import QNetwork
from src.baselines.expected_cost import (
    entropy_then_expected_reward,
    expected_reward_predict,
    expected_reward_with_refer,
    tune_class_weights,
    weighted_prob_predict,
)
from src.data.ham_features import lesion_level_split, load_oof_bundle
from src.evaluation.metrics import (
    SCALAR_METRICS,
    evaluate_predictions,
    mean_table_reward,
    summarize_metrics,
)
from src.rewards import CLASS_NAMES, DIAGNOSIS_REWARD_TABLE, REFER_ACTION, reward_table_with_refer

N_BOOT = 2000
BOOT_SEED = 0
REFER_SETTINGS = {"rm1": -1.0, "rm0p5": -0.5, "r0": 0.0}
RL_RUNS = {
    "probs_only": "phase3d_prior_mse_probs_only",
    "rm1": "phase3e_prior_mse_unc_refer_rm1",
    "rm0p5": "phase3e_prior_mse_unc_refer_rm0p5",
    "r0": "phase3e_prior_mse_unc_refer_r0",
}
METRIC_KEYS = [
    "balanced_accuracy",
    "mel_sensitivity",
    "bcc_sensitivity",
    "mean_reward",
    "malignant_mismanagement",
    "benign_false_alarm",
    "refer_rate",
]


def refer_rate_fn(y_true, y_pred):
    return float(np.mean(np.asarray(y_pred) == REFER_ACTION))


def metrics_for_table(table: np.ndarray):
    m = dict(SCALAR_METRICS)
    m["mean_reward"] = lambda yt, yp, _t=table: mean_table_reward(yt, yp, table=_t)
    m["refer_rate"] = refer_rate_fn
    return m


def eval_dict(y, pred, table):
    return evaluate_predictions(y, pred, reward_table=table)


def mean_dicts(dicts):
    keys = dicts[0].keys()
    out = {}
    for k in keys:
        vals = [d[k] for d in dicts if isinstance(d[k], (int, float)) and np.isfinite(d[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


@torch.no_grad()
def dqn_predict(ckpt_dir: Path, states: np.ndarray, n_features: int, n_actions: int, device):
    """Return (n_seeds, N) predictions."""
    out = []
    for sd in sorted(ckpt_dir.glob("seed_*")):
        if not (sd / "q_network.pt").exists():
            continue
        q = QNetwork(n_features=n_features, n_classes=0, n_actions=n_actions, dropout=0.05).to(device)
        q.load_state_dict(torch.load(sd / "q_network.pt", map_location=device, weights_only=True))
        q.eval()
        chunks = []
        for i in range(0, len(states), 256):
            s = torch.tensor(states[i : i + 256], dtype=torch.float32, device=device)
            chunks.append(torch.argmax(q(s), dim=1).cpu().numpy())
        out.append(np.concatenate(chunks))
    return np.stack(out, axis=0)


def tau_for_target_refer_rate(entropy_val: np.ndarray, target_rate: float) -> float:
    if target_rate <= 0:
        return float(entropy_val.max() + 1e-6)
    return float(np.quantile(entropy_val, 1.0 - target_rate))


def fold_avg_metric(y, pred_folds, table, metric_name, idx=None):
    """pred_folds: list of (N,) preds. Average metric over folds (optionally on idx)."""
    mets = metrics_for_table(table)
    fn = mets[metric_name]
    vals = []
    for pred in pred_folds:
        if idx is None:
            vals.append(fn(y, pred))
        else:
            vals.append(fn(y[idx], pred[idx]))
    return float(np.mean(vals))


def bootstrap_fold_avg(y, pred_folds, table, n_boot=N_BOOT, seed=BOOT_SEED):
    """Resample lesions; keep all folds; fold-average each metric."""
    mets = metrics_for_table(table)
    n = len(y)
    rng = np.random.default_rng(seed)
    point = {k: fold_avg_metric(y, pred_folds, table, k) for k in mets}
    boots = {k: [] for k in mets}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        for k in mets:
            boots[k].append(fold_avg_metric(y, pred_folds, table, k, idx=idx))
    out = {}
    for k in mets:
        arr = np.asarray(boots[k], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        out[k] = {
            "estimate": point[k],
            "ci_low": float(np.quantile(finite, 0.025)) if len(finite) else float("nan"),
            "ci_high": float(np.quantile(finite, 0.975)) if len(finite) else float("nan"),
        }
    return out


def fmt_ci(d):
    return f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def fmt_ms(summary, k):
    return f"{summary[k]['mean']:.3f} ± {summary[k]['std']:.3f}"


def load_fold_bundles(folds_dir: Path):
    z = np.load(folds_dir / "folds.npz")
    return {
        "labels": z["labels"].astype(np.int64),
        "probs": z["fold_means"].astype(np.float32),  # (F, N, 7)
        "ent_std": z["fold_ents"].astype(np.float32),
        "mi_std": z["fold_mis"].astype(np.float32),
        "ent_raw": z["fold_ents_raw"].astype(np.float32) if "fold_ents_raw" in z.files else None,
    }


def states_probs(probs_f):
    return probs_f


def states_unc(probs_f, ent_f, mi_f):
    return np.concatenate([probs_f, ent_f[:, None], mi_f[:, None]], axis=1).astype(np.float32)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ham = load_oof_bundle("ham", source="oof_prior")
    ens = load_oof_bundle("isic_test", source="oof_prior")
    assert ham.lesion_ids is not None
    _, val_idx = lesion_level_split(ham.lesion_ids, ham.labels, 0.2, 111)
    folds = load_fold_bundles(ROOT / "features/oof_prior/isic_test_folds")
    y = folds["labels"]
    n_folds = folds["probs"].shape[0]
    assert np.array_equal(y, ens.labels)

    z_ham = np.load(ROOT / "features/oof_prior/ham/bundle.npz")
    ent_ham = z_ham["pred_entropy_raw"].astype(np.float64)

    out = ROOT / "results" / "raw" / "phase3e_prior_mse_eval"
    out.mkdir(parents=True, exist_ok=True)
    T7 = DIAGNOSIS_REWARD_TABLE

    tune = tune_class_weights(
        ham.probs[val_idx], ham.labels[val_idx], malignant_grid=(0.5, 1, 2, 4, 8), benign_grid=(0.5, 1, 2)
    )
    (out / "weight_tuning.json").write_text(json.dumps(tune, indent=2))
    w = np.array(tune["weights"])

    # ---- build per-fold predictions for deterministic methods ----
    det_fold_preds = {}  # name -> list of (N,) over folds
    det_tables = {}
    for f in range(n_folds):
        p = folds["probs"][f]
        det_fold_preds.setdefault("cnn_argmax", []).append(p.argmax(1))
        det_fold_preds.setdefault("expected_reward", []).append(expected_reward_predict(p, T7))
        det_fold_preds.setdefault("weighted_probs", []).append(weighted_prob_predict(p, w))
        for tag, rr in REFER_SETTINGS.items():
            Tr = reward_table_with_refer(rr)
            name = f"expected_reward_refer_{tag}"
            det_fold_preds.setdefault(name, []).append(expected_reward_with_refer(p, Tr, REFER_ACTION, rr))
            det_tables[name] = Tr
    det_tables.update({"cnn_argmax": T7, "expected_reward": T7, "weighted_probs": T7})

    # ---- RL val refer rates for matched τ ----
    val_refer = {}
    for tag, rid in RL_RUNS.items():
        p = ROOT / "results" / "raw" / rid / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            val_refer[tag] = float(s["rl_val_summary"].get("refer_rate", {"mean": 0.0})["mean"])

    matched = {}
    for tag, rr in REFER_SETTINGS.items():
        if tag not in val_refer:
            continue
        target = val_refer[tag]
        tau = tau_for_target_refer_rate(ent_ham[val_idx], target)
        pred_val = entropy_then_expected_reward(ham.probs[val_idx], ent_ham[val_idx], tau, T7, REFER_ACTION)
        fold_preds = []
        for f in range(n_folds):
            ent_f = folds["ent_raw"][f] if folds["ent_raw"] is not None else folds["ent_std"][f]
            fold_preds.append(
                entropy_then_expected_reward(folds["probs"][f], ent_f, tau, T7, REFER_ACTION)
            )
        matched[tag] = {
            "tau": tau,
            "target_val_refer_rate": target,
            "achieved_val_refer_rate": float(np.mean(pred_val == REFER_ACTION)),
        }
        name = f"entropy_matched_{tag}"
        det_fold_preds[name] = fold_preds
        det_tables[name] = reward_table_with_refer(rr)

    # ---- τ sweep on fold 0 entropy for plot (use mean over folds of metrics) ----
    # Use HAM-val quantiles on ent_ham; evaluate fold-averaged mism/refer on ISIC
    taus = np.quantile(ent_ham[val_idx], np.linspace(0.0, 0.999, 60))
    sweep = []
    for tau in taus:
        fold_preds = [
            entropy_then_expected_reward(
                folds["probs"][f],
                folds["ent_raw"][f] if folds["ent_raw"] is not None else folds["ent_std"][f],
                float(tau),
                T7,
                REFER_ACTION,
            )
            for f in range(n_folds)
        ]
        sweep.append(
            {
                "tau": float(tau),
                "refer_rate": fold_avg_metric(y, fold_preds, reward_table_with_refer(-1.0), "refer_rate"),
                "malignant_mismanagement": fold_avg_metric(
                    y, fold_preds, reward_table_with_refer(-1.0), "malignant_mismanagement"
                ),
            }
        )

    # ---- primary: det CIs ----
    det_ci = {}
    det_point = {}
    for name, preds in det_fold_preds.items():
        table = det_tables[name]
        det_ci[name] = bootstrap_fold_avg(y, preds, table)
        det_point[name] = {k: det_ci[name][k]["estimate"] for k in METRIC_KEYS}

    # ---- RL stacks per fold ----
    rl_seed_fold_avg = {}  # tag -> list of metric dicts per seed (fold-averaged)
    rl_fold_preds_by_seed = {}  # tag -> list over seeds of list-over-folds of preds
    for tag, rid in RL_RUNS.items():
        d = ROOT / "results" / "raw" / rid
        if not d.exists() or not any(d.glob("seed_*/q_network.pt")):
            print("missing", rid)
            continue
        n_feat, n_act = (7, 7) if tag == "probs_only" else (9, 8)
        table = T7 if tag == "probs_only" else reward_table_with_refer(REFER_SETTINGS[tag])
        # predictions: for each fold, (n_seeds, N)
        per_fold_stacks = []
        for f in range(n_folds):
            if tag == "probs_only":
                st = states_probs(folds["probs"][f])
            else:
                st = states_unc(folds["probs"][f], folds["ent_std"][f], folds["mi_std"][f])
            per_fold_stacks.append(dqn_predict(d, st, n_feat, n_act, device))
        n_seeds = per_fold_stacks[0].shape[0]
        seed_rows = []
        seed_fold_preds = []
        for s in range(n_seeds):
            preds_s = [per_fold_stacks[f][s] for f in range(n_folds)]
            seed_fold_preds.append(preds_s)
            seed_rows.append(
                {k: fold_avg_metric(y, preds_s, table, k) for k in metrics_for_table(table)}
            )
        rl_seed_fold_avg[tag] = seed_rows
        rl_fold_preds_by_seed[tag] = seed_fold_preds

    rl_summary = {tag: summarize_metrics(rows) for tag, rows in rl_seed_fold_avg.items()}

    # ---- secondary: ensemble ----
    secondary = {}
    secondary["expected_reward"] = eval_dict(ens.labels, expected_reward_predict(ens.probs, T7), T7)
    if "probs_only" in RL_RUNS:
        d = ROOT / "results" / "raw" / RL_RUNS["probs_only"]
        stack = dqn_predict(d, ens.states_probs, 7, 7, device)
        rows = [eval_dict(ens.labels, stack[s], T7) for s in range(stack.shape[0])]
        secondary["dqn_probs_only"] = summarize_metrics(rows)
        secondary["dqn_probs_only_seeds"] = rows

    # ---- gap report ----
    er_r_fold = det_point["expected_reward"]["mean_reward"]
    dqn_r_fold = rl_summary["probs_only"]["mean_reward"]["mean"] if "probs_only" in rl_summary else float("nan")
    er_r_ens = secondary["expected_reward"]["mean_reward"]
    dqn_r_ens = secondary["dqn_probs_only"]["mean_reward"]["mean"] if "dqn_probs_only" in secondary else float("nan")
    gap = {
        "ensemble": {
            "er_mean_reward": er_r_ens,
            "dqn_mean_reward": dqn_r_ens,
            "er_minus_dqn": er_r_ens - dqn_r_ens,
        },
        "per_fold_primary": {
            "er_mean_reward": er_r_fold,
            "dqn_mean_reward": dqn_r_fold,
            "er_minus_dqn": er_r_fold - dqn_r_fold,
        },
        "gap_shrinks": bool((er_r_fold - dqn_r_fold) < (er_r_ens - dqn_r_ens) - 1e-12),
    }

    # ---- confusion: fold-0 E[R] vs probs-only majority on fold-0 ----
    er0 = det_fold_preds["expected_reward"][0]
    cm_er = confusion_matrix(y, er0, labels=list(range(7))).tolist()
    cm_dqn = None
    if "probs_only" in rl_fold_preds_by_seed:
        from scipy import stats as sp_stats

        stack0 = np.stack([rl_fold_preds_by_seed["probs_only"][s][0] for s in range(len(rl_fold_preds_by_seed["probs_only"]))])
        maj, _ = sp_stats.mode(stack0, axis=0, keepdims=False)
        cm_dqn = confusion_matrix(y, np.asarray(maj).ravel().astype(np.int64), labels=list(range(7))).tolist()
        (out / "confusion_probs_only_dqn_majority_fold0.json").write_text(
            json.dumps({"labels": CLASS_NAMES, "matrix": cm_dqn, "fold": 0}, indent=2)
        )
    (out / "confusion_expected_reward_fold0.json").write_text(
        json.dumps({"labels": CLASS_NAMES, "matrix": cm_er, "fold": 0}, indent=2)
    )

    # ---- plot ----
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(
        [s["refer_rate"] for s in sweep],
        [s["malignant_mismanagement"] for s in sweep],
        "-",
        color="gray",
        label="entropy→E[R] τ sweep (per-fold avg)",
    )
    colors = {"rm1": "C0", "rm0p5": "C1", "r0": "C2"}
    for tag in ("rm1", "rm0p5", "r0"):
        if tag in rl_seed_fold_avg:
            xs = [r["refer_rate"] for r in rl_seed_fold_avg[tag]]
            ys = [r["malignant_mismanagement"] for r in rl_seed_fold_avg[tag]]
            ax.scatter(xs, ys, color=colors[tag], label=f"unc+refer DQN R={REFER_SETTINGS[tag]} (seeds)", zorder=3)
        if f"entropy_matched_{tag}" in det_point:
            m = det_point[f"entropy_matched_{tag}"]
            ax.scatter([m["refer_rate"]], [m["malignant_mismanagement"]], marker="x", color=colors[tag], s=70, zorder=4)
    if "probs_only" in rl_seed_fold_avg:
        ax.scatter(
            [0] * len(rl_seed_fold_avg["probs_only"]),
            [r["malignant_mismanagement"] for r in rl_seed_fold_avg["probs_only"]],
            color="k",
            marker="^",
            label="probs-only DQN (seeds)",
            zorder=3,
        )
    ax.scatter([0], [det_point["expected_reward"]["malignant_mismanagement"]], color="C3", marker="D", label="E[R]")
    ax.set_xlabel("refer rate (ISIC, per-fold avg)")
    ax.set_ylabel("malignant mismanagement (ISIC, per-fold avg)")
    ax.set_title("Phase 3e (prior+MSE): mismanagement vs refer rate")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "phase3e_mismanagement_vs_refer_rate.png", dpi=160)
    plt.close(fig)

    # ---- table (primary) ----
    lines = ["method\t" + "\t".join(METRIC_KEYS)]
    for name in det_fold_preds:
        lines.append(name + "\t" + "\t".join(fmt_ci(det_ci[name][k]) for k in METRIC_KEYS))
    for tag in rl_summary:
        lines.append(f"dqn_{tag}\t" + "\t".join(fmt_ms(rl_summary[tag], k) for k in METRIC_KEYS))
    (out / "table_primary.tsv").write_text("\n".join(lines) + "\n")

    # secondary table snippet
    sec_lines = ["method\t" + "\t".join(METRIC_KEYS)]
    sec_lines.append(
        "expected_reward_ensemble\t"
        + "\t".join(f"{secondary['expected_reward'][k]:.3f}" for k in METRIC_KEYS)
    )
    if "dqn_probs_only" in secondary:
        sec_lines.append(
            "dqn_probs_only_ensemble\t"
            + "\t".join(fmt_ms(secondary["dqn_probs_only"], k) for k in METRIC_KEYS)
        )
    (out / "table_secondary_ensemble.tsv").write_text("\n".join(sec_lines) + "\n")

    summary = {
        "features": "oof_prior",
        "loss": "mse",
        "isic_eval": "primary=per_fold_average; secondary=ensemble",
        "n_folds": n_folds,
        "weight_tuning": {
            "n_configurations": tune["n_configurations"],
            "best_weights": tune["weight_by_class"],
            "val_mean_reward": tune["val_mean_reward"],
        },
        "rl_val_refer_rate": val_refer,
        "matched_entropy_baselines": matched,
        "tau_sweep_isic_per_fold": sweep,
        "deterministic_primary": {"point": det_point, "bootstrap_cis": det_ci},
        "rl_primary": {tag: {"summary": rl_summary[tag], "seeds": rl_seed_fold_avg[tag]} for tag in rl_summary},
        "secondary_ensemble": secondary,
        "dqn_vs_er_gap": gap,
        "figure": str(fig_dir / "phase3e_mismanagement_vs_refer_rate.png"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== PRIMARY (per-fold avg) ===")
    print("\n".join(lines))
    print("\n=== SECONDARY (ensemble) ===")
    print("\n".join(sec_lines))
    print("\n=== DQN vs E[R] gap ===")
    print(json.dumps(gap, indent=2))
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
