# Phase 3 — OOF matched baselines + one-step unc/refer DQN

Date: 2026-10-24. Features: `features/oof/`. Eval: `results/raw/phase3_oof_eval/`.  
**Phase 1 reproduction trainer untouched** (`train_onestep_dqn.py` + Skin_RL TD quirk).

## TD target (important)

| Trainer | Terminal target | Used for |
|---------|-----------------|----------|
| Phase 1 / Skin_RL | `(r+γ maxQ')(1−d) − d` → **forced −1** when done | Reproduction only |
| Phase 3+ `train_onestep_dqn_v2.py` | `r + γ maxQ'(1−d)` → **y = r** when done | All OOF DQNs below |

Phase 3 episodes are **one lesion** (`n_patients=1`), so every transition is terminal — the Skin_RL quirk would wipe the table reward. Tests: `tests/test_td_target.py`.

## Matched non-RL baselines (OOF probs)

Weight grid = **original pre-specified** only: malignant `{0.5,1,2,4,8}` × benign `{0.5,1,2}` → **10 125** configs (HAM OOF val).  
Refer reward primary **−1** (upstream `unkn`). Referred malignant = **not** mismanagement. Always report refer rate.

| Method | Bacc | MEL | Mean R | Malig. mism. | Refer |
|--------|------|-----|--------|--------------|-------|
| OOF CNN | 0.770 [0.733, 0.804] | 0.743 | 0.525 | 0.117 | 0 |
| Expected reward | 0.727 | 0.901 | 0.283 | 0.026 | 0 |
| Weighted probs | 0.721 | 0.491 | **0.581** | 0.290 | 0 |
| **(a)** Expected reward + refer | 0.717 | 0.883 | 0.284 | 0.023 | 0.036 |
| **(b)** Entropy→expected-reward | 0.588 | 0.532 | 0.186 | **0.020** | 0.283 |

**(b)** τ grid: `linspace(0.05, 2.0, 40)` on HAM OOF val mean reward → **τ = 1.05** (val R 0.247).

Best weighted weights (val R 0.537): `mel=0.5,…,nv=2` (see `weight_tuning.json`).

## RL (per-seed mean ± SD; standard TD; checkpoint = val reward)

| Method | Bacc | MEL | Mean R | Malig. mism. | Refer |
|--------|------|-----|--------|--------------|-------|
| Probs-only DQN | 0.583 ± 0.042 | 0.450 ± 0.085 | 0.468 ± 0.070 | 0.358 ± 0.037 | 0 |
| Unc+refer DQN (r=−1) | 0.519 ± 0.040 | 0.436 ± 0.055 | 0.497 ± 0.041 | 0.302 ± 0.020 | 0.065 ± 0.030 |

### Refer-reward sensitivity (same architecture)

| Refer R | Bacc | Mean R | Malig. mism. | Refer rate |
|---------|------|--------|--------------|------------|
| −1 (primary) | 0.519 ± 0.040 | 0.497 ± 0.041 | 0.302 ± 0.020 | 0.065 ± 0.030 |
| −0.5 | 0.461 ± 0.069 | 0.526 ± 0.040 | 0.269 ± 0.019 | 0.126 ± 0.030 |
| 0 | 0.404 ± 0.029 | **0.612 ± 0.035** | **0.195 ± 0.024** | 0.223 ± 0.036 |

## Paired tests (median p over matched seeds)

Vs **probs-only DQN**: unc+refer improves mismanagement (median p≈0) and mean reward (median p≈0.05).  
Vs **(b) entropy→expected-reward**: unc+refer higher mean reward (median ΔR≈+0.31, p≈0) but **worse** mismanagement than the aggressive refer rule.

## Takeaway

OOF CNN and weighted-probs remain strongest on reward/bacc. One-step DQN with corrected TD still does not beat them on this OOF state; softer refer rewards increase refer rate and cut mismanagement at the cost of bacc. Phase 4 should make uncertainty/metadata **optional** (sequential cost) rather than always-on features.
