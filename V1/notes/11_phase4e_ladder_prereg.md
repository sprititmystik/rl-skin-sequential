# Phase 4e — Barata DQN ladder (PRE-REGISTERED before runs)

Date: 2026-11-05. **No training results in this file at pre-registration.**

## Setting

- State: Phase 1 reproduction — Skin_RL HAM **features∥probs**; ISIC features **×(10015/5000)** + released-model probs.
- Splits: lesion-level GroupShuffleSplit, `val_fraction=0.2`, `split_seed=111` (same as Phase 1).
- Test: ISIC 2018 Task 3 (n=1511, easter egg dropped).
- Seeds: **5** per rung. One job at a time.

## Decision budget

Lesion decisions matched within each rung’s design; cumulative rungs keep L0’s **15 000** decisions until L5:

| Rung | Episodes × lesions/ep | Decisions |
|------|----------------------|-----------|
| L0–L2 | 150 × 100 | 15 000 |
| L3–L4 | 15 000 × 1 | 15 000 |
| L5 | 60 000 × 1 | 60 000 |

## Ladder (each rung = previous + one change)

| Rung | Change |
|------|--------|
| **L0** | Barata recipe as reproduced: Huber, Skin_RL terminal **y=−1** quirk, 100-lesion episodes γ=0.99, lr=0.025, ε 0.2→0.1 |
| **L1** | + correct terminal target (**y = r** on done) |
| **L2** | + **MSE** loss instead of Huber |
| **L3** | + **one-lesion** episodes (contextual bandit; γ irrelevant) |
| **L4** | + **prior-corrected** probs in the state (features unchanged; prior from RL-train) |
| **L5** | + our trainer settings: **lr 1e−3**, **60k** decisions, **ε 1.0→0.05** |

## Endpoints (pre-registered)

- **Primary:** ISIC mean table reward; ISIC malignant mismanagement.
- **Secondary:** balanced accuracy, MEL/BCC sensitivity, benign false alarm, seed SD.
- **Reference:** expected-reward rule on the **same** probs used by that rung’s state.
- **Tests:** paired bootstrap each rung vs previous; L5 vs L0.
- **Figure:** bar chart of primary metrics per rung.

## Success / interpretation (descriptive, not a hard gate)

Ladder isolates which inherited Barata/Skin_RL choices hurt ISIC reward and mismanagement under the Phase 1 feature setting. Not a claim about sequential agents (4b–4d).

## Results

*Filled after runs — see update section below / `results/raw/phase4e_ladder/`.*
