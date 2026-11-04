# Phase 4a fixes + Phase 4b sequential DQN

Date: 2026-11-04.

## 4a fix — VOI with lesion-grouped 5-fold CV

Pooled OOF logistic predictions on all HAM (`features/oof_prior/ham_fused/`). Report: `results/raw/phase4a_voi_cv/voi_cv_report.json`.

| Model | Mean R [95% CI] | MEL | Mism. | NLL |
|-------|-----------------|-----|-------|-----|
| (a) probs | 0.501 | — | — | 0.533 |
| (b) + metadata | **0.566** | — | — | **0.494** |
| (c) + unc | — | — | — | — |

ΔR (b)−(a) = **+0.066** (stronger than the underpowered single-split +0.047). Multiclass NLL also favours (b). These fused probs are the HAM-side fused model from now on.

## 4a fix — gated baselines on ISIC (θ from HAM)

Localisation check: **no ISIC categories outside HAM encoder**.  
θ chosen to max HAM fused-CV net R; evaluated on ISIC per-fold. HAM in-sample curve kept as secondary (`phase4a_gated_ham_insample_theta.png`).

| c | Never netR | Always netR | Gated netR | Gated req |
|---|------------|-------------|------------|-----------|
| 0 | 0.505 | 0.458 | 0.465 | 0.98 |
| 0.05 | 0.505 | 0.408 | **0.539** | 0.31 |
| 0.1 | 0.505 | 0.358 | **0.524** | 0.31 |
| 0.25 | 0.505 | 0.208 | 0.503 | 0.18 |

Note: always-request **hurts** on ISIC vs never (domain shift of logistic-b); gated still helps at c∈{0.05,0.1}.

## Phase 4b — sequential Double DQN

Env: max 3 steps, γ=1, refer −1, masked repeat requests. Agent: Double DQN, MSE, lr 1e−3, action mask in selection **and** Bellman max; target every 2k steps; 150k episodes; ε 1.0→0.05 over first 50%; 5 seeds; checkpoint on HAM val **net** reward.

### Sanity gates — **STOPPED** (mid-costs not trained)

**c=0:** mean meta request rate **0.468** (need ≥0.9) ✗; netR **0.607** ≥ always−0.02 (0.572) ✓ → **FAIL**.  
Per-seed meta rates: 0.33, 0.31, 0.80, 0.31, 0.59. Agent learns **selective** requesting (higher netR than always) but does not satisfy the near-always request-rate gate.

**c=2:** meta request rate **0.000** ≤ 0.05 ✓; table R **0.569** vs Phase 3d probs-only DQN val R **0.579** (|Δ|=0.010 ≤ 0.02) ✓ → **PASS** (after correcting an initial bug that compared to the E[R] rule instead of probs-only DQN).

### Diagnosis

The **c=0** rate gate and netR checkpoint objective conflict: at zero cost, selective request of informative lesions maximises val netR (~0.60) while a ≥90% request policy is not selected. **c=2** behaves as intended (never pay for info). Mid costs {0.05, 0.1, 0.25} and ISIC eval/figure held until the c=0 gate is revised. Options for retry (not done unilaterally): (i) reward shaping / Lagrange for request rate at c=0; (ii) checkpoint on rate-constrained objective; (iii) loosen rate gate to “beats always within 0.02” only.

PPO deferred to 4c.
