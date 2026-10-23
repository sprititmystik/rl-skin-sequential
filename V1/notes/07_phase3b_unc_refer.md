# Phase 3b — One-step DQN on OOF probs ± uncertainty + refer

Date: 2026-10-23. Features: Phase 3a `features/oof/`. Refer reward = Skin_RL `unkn` **−1**. Split: lesion-level seed 111. RL primary = per-seed mean ± SD.

## Setup

| Method | State | Actions |
|--------|-------|---------|
| OOF CNN | probs | argmax |
| Expected reward (7) | probs | Bayes on 7-col table |
| Expected reward (8) | probs | Bayes on table + refer col |
| Entropy→refer | probs + entropy | refer if H≥τ (τ=1.2 tuned on HAM val R) |
| Probs-only DQN | 7 probs | 7 diagnoses |
| Unc+refer DQN | probs + H + MI (9) | 7 + refer |

## ISIC test (OOF ensemble features)

| Method | Bacc | MEL | Mean R | Malig. mismanage | Refer rate |
|--------|------|-----|--------|------------------|------------|
| OOF CNN | 0.770 | 0.743 | 0.525 | 0.117 | 0 |
| Expected reward 7 | 0.727 | 0.901 | 0.283 | 0.026 | 0 |
| Expected reward 8 | 0.717 | 0.883 | 0.284 | 0.023 | 0.036 |
| Entropy→refer (τ=1.2) | 0.673 | 0.596 | 0.414 | 0.068 | 0.161 |
| Probs-only DQN | 0.599 ± 0.035 | 0.496 ± 0.027 | 0.518 ± 0.030 | 0.331 ± 0.020 | 0 |
| Unc+refer DQN | 0.518 ± 0.016 | 0.426 ± 0.128 | 0.469 ± 0.055 | 0.305 ± 0.042 | 0.053 ± 0.034 |

## Takeaway

Gates from 3a still hold (uncertainty is informative), but **this one-step DQN recipe does not beat OOF CNN** on the OOF state, and unc+refer does not beat matched probs-only under refer=−1. Entropy-threshold refer lowers mismanagement vs CNN at a refer cost. Next: tune DQN / refer reward, or move to **Phase 4 sequential** (pay for uncertainty/metadata before committing).
