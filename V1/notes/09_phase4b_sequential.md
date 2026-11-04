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

### Sanity gates

**c=0 (corrected):** The ≥0.9 request-rate gate was a **mis-specification** (see `notes/08`). At zero cost, request only strictly helps when metadata changes the E[R] diagnosis; otherwise \(Q(\mathrm{request})\approx Q(\mathrm{diagnose})\). **No Lagrange / reward shaping.**

Correct criterion: netR ≥ always−0.02. Observed netR **0.607** ≥ always **0.572** − 0.02 → **PASS**.  
Mean meta request rate 0.468 (selective, as expected). Per-seed: 0.33, 0.31, 0.80, 0.31, 0.59.

**c=2:** meta request rate **0.000** ≤ 0.05 ✓; table R **0.569** vs Phase 3d probs-only DQN val R **0.579** (|Δ|=0.010 ≤ 0.02) ✓ → **PASS** (after correcting an initial bug that compared to the E[R] rule instead of probs-only DQN).

### Indifference diagnostic (c=0 agent, HAM val)

Split val lesions by whether fused models (a)/(b) change the E[R] decision (~10.1% change). Mean request rates over 5 seeds:

| Group | Request rate |
|-------|--------------|
| Decision changes (a≠b) | **0.817** |
| Decision same (indifferent) | **0.429** |

Matches theory: high where metadata matters; ~arbitrary where indifferent (seed 2 nearly always requests even when same ≈0.80). Report: `results/raw/phase4b_c0_indifference/summary.json`.

### Mid-cost training (HAM val)

c ∈ {0.05, 0.1, 0.25}, 3 seeds each, one job at a time, resume per (cost, seed), checkpoint every 10k episodes.

| c | val netR | meta req | unc req |
|---|----------|----------|---------|
| 0.05 | 0.599 | 0.278 | ~0.15 |
| 0.1 | 0.581 | 0.285 | ~0.05 |
| 0.25 | 0.542 | 0.157 | ~0.03 |

### ISIC per-fold primary (all costs)

θ for gated matched to agent’s **HAM-val** metadata request rate. Mean ± SD over seeds; paired bootstrap vs matched gated (median p over seeds). Figure: `results/figures/phase4b_netR_vs_cost.png`. Full: `results/raw/phase4b_seq_eval/`.

| c | DDQN netR | table R | MEL | BCC | mism. | bFA | meta req | **unc req** | refer | never | always | gated | Δ vs gated (med p) |
|---|-----------|---------|-----|-----|-------|-----|----------|-------------|-------|-------|--------|-------|--------------------|
| 0 | 0.477±0.031 | 0.477 | 0.607 | 0.670 | 0.249 | 0.111 | 0.488 | **0.305±0.195** | 0.015 | 0.505 | 0.458 | 0.547 | −0.070 (0.001) |
| 0.05 | 0.455±0.008 | 0.478 | 0.609 | 0.657 | 0.256 | 0.110 | 0.299 | **0.158±0.107** | 0.010 | 0.505 | 0.408 | 0.540 | −0.085 (0) |
| 0.1 | 0.453±0.028 | 0.490 | 0.608 | 0.671 | 0.240 | 0.109 | 0.306 | **0.062±0.013** | 0.019 | 0.505 | 0.358 | 0.523 | −0.070 (0) |
| 0.25 | 0.445±0.044 | 0.496 | 0.632 | 0.692 | 0.225 | 0.126 | 0.170 | **0.033±0.021** | 0.012 | 0.505 | 0.208 | 0.506 | −0.061 (0) |
| 2 | 0.472±0.009 | 0.472 | 0.627 | 0.702 | 0.209 | 0.136 | 0.000 | **0.000±0.000** | 0.024 | 0.505 | — | 0.505 | −0.033 (0.012) |

**Uncertainty request rate:** VOI said unc alone adds ≈0 R, so expect ≈0 requests. Observed: high/variable at c=0 (free; indifference), then falls with cost → **0.00 at c=2**. Not identically zero at mid costs, but small by c≥0.1.

**Takeaway:** On ISIC, matched-rate gated (and never) beat sequential DDQN on net R at all costs (paired tests significant). Agent request rates track cost; table R rises slightly as it requests less. Domain shift / policy transfer limits RL vs the logistic-gated oracle on ISIC. PPO deferred to 4c.
