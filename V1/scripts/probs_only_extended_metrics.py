#!/usr/bin/env python3
"""Extended test metrics for probs-only DQN vs CNN (canonical mismanagement def)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import QNetwork
from src.data.ham_features import load_isic_test_bundle
from src.evaluation.metrics import evaluate_classifier, evaluate_predictions


@torch.no_grad()
def predict(q_net, states, device):
    q_net.eval()
    out = []
    for i in range(0, len(states), 256):
        s = torch.tensor(states[i : i + 256], dtype=torch.float32, device=device)
        out.append(torch.argmax(q_net(s), dim=1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    out = ROOT / "results" / "raw" / "phase1_diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    test = load_isic_test_bundle()
    cnn = evaluate_classifier(test.probs, test.labels)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt_root = ROOT / "results" / "raw" / "phase1_onestep_dqn_probs_only"
    rows = []
    for seed in range(5):
        q = QNetwork(n_features=7, n_classes=0, n_actions=7, dropout=0.05).to(device)
        q.load_state_dict(
            torch.load(ckpt_root / f"seed_{seed}" / "q_network.pt", map_location=device, weights_only=True)
        )
        pred = predict(q, test.probs.astype(np.float32), device)
        m = evaluate_predictions(test.labels, pred)
        rows.append(
            {
                "seed": seed,
                "balanced_accuracy": m["balanced_accuracy"],
                "mel_sensitivity": m["mel_sensitivity"],
                "bcc_sensitivity": m["bcc_sensitivity"],
                "mean_reward": m["mean_reward"],
                "malignant_mismanagement": m["malignant_mismanagement"],
                "benign_false_alarm": m["benign_false_alarm"],
                "accuracy": m["accuracy"],
            }
        )

    def ms(key):
        a = np.array([r[key] for r in rows], float)
        return {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "values": a.tolist()}

    report = {
        "definition": "malignant_mismanagement = true {mel,bcc,akiec} predicted benign (malignant↔malignant OK)",
        "cnn_test": {
            "balanced_accuracy": cnn["balanced_accuracy"],
            "mel_sensitivity": cnn["mel_sensitivity"],
            "bcc_sensitivity": cnn["bcc_sensitivity"],
            "mean_reward": cnn["mean_reward"],
            "malignant_mismanagement": cnn["malignant_mismanagement"],
            "benign_false_alarm": cnn["benign_false_alarm"],
            "accuracy": cnn["accuracy"],
        },
        "probs_only_rl": {
            "seeds": rows,
            "summary": {k: ms(k) for k in rows[0] if k != "seed"},
        },
    }
    (out / "probs_only_extended_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["cnn_test"], indent=2))
    print(json.dumps(report["probs_only_rl"]["summary"], indent=2))


if __name__ == "__main__":
    main()
