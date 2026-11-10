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

## Results (filled after runs)

Figure: `results/figures/phase4e_ladder_primary.png`. Full: `results/raw/phase4e_ladder/summary.json`.

### Primary (ISIC, mean ± SD over 5 seeds)

| Rung | mean R | mism. | bacc | MEL | BCC | bFA | E[R] (same probs) |
|------|--------|-------|------|-----|-----|-----|-------------------|
| L0 | **0.703±0.023** | 0.123±0.025 | 0.755 | 0.808 | — | — | 0.638 |
| L1 | 0.680±0.036 | 0.139±0.028 | 0.753 | 0.788 | — | — | 0.638 |
| L2 | 0.687±0.043 | 0.126±0.016 | 0.752 | 0.807 | — | — | 0.638 |
| L3 | 0.677±0.019 | 0.114±0.012 | 0.753 | 0.827 | — | — | 0.638 |
| L4 | 0.662±0.030 | 0.121±0.027 | 0.715 | 0.839 | — | — | 0.749 |
| L5 | 0.659±0.018 | **0.089±0.013** | 0.727 | 0.868 | — | — | 0.749 |

### Paired (median p over seeds)

| Contrast | ΔR (med p) | Δ mism (med p) |
|----------|------------|----------------|
| L1 vs L0 | −0.023 (0.35) | +0.016 (0.012) |
| L2 vs L1 | +0.007 (0.22) | −0.014 (0.029) |
| L3 vs L2 | −0.010 (0.23) | −0.012 (0.14) |
| L4 vs L3 | −0.015 (0.23) | +0.007 (0.43) |
| L5 vs L4 | −0.004 (0.79) | **−0.032 (0.022)** |
| **L5 vs L0** | −0.045 (0.24) | **−0.035 (0.003)** |

### Takeaway

On the Phase 1 rescaled setting, **L0 already beats E[R] on mean R** (0.703 vs 0.638). Fixing the TD quirk / MSE / one-lesion / prior / our schedule does **not** raise mean R further; L5 **cuts malignant mismanagement** vs L0 (0.089 vs 0.123, paired p≈0.003) at a non-significant cost in R. Prior correction (L4) raises the E[R] reference but the DQN does not catch it on mean R.

## Post-hoc rung L6 (added after seeing L0→L5)

**Not pre-registered.** Added after the ladder results, motivated by Phase 1 domain AUROC ≈1.0 on the 512-d ResNet features vs ≈0.6 on probs (features carry a domain cue that can inflate ISIC reward under the Barata recipe).

| Rung | Change |
|------|--------|
| **L6** | L5 settings + **state = prior-corrected probs only** (drop 512-d features). Same 5 seeds, 60k one-lesion decisions. |

Endpoints: same ISIC primary/secondary; paired L6 vs L5, L6 vs L0, and L6 vs E[R] on the same prior-corrected probs (reference 0.749). Figure updated with L6 marked post-hoc.

### L6 results

| Rung | mean R | mism. | bacc | MEL | BCC | bFA | E[R] |
|------|--------|-------|------|-----|-----|-----|------|
| L5 | 0.659±0.018 | 0.089±0.013 | 0.727 | 0.868 | 0.723 | 0.187 | 0.749 |
| **L6** (post-hoc) | **0.594±0.058** | 0.097±0.019 | 0.715 | 0.851 | 0.744 | 0.201 | 0.749 |
| L0 | 0.703±0.023 | 0.123±0.025 | 0.755 | 0.808 | 0.778 | 0.154 | 0.638 |

Paired (mean Δ; median bootstrap *p*):

| Contrast | ΔR (med *p*) | Δ mism (med *p*) |
|----------|--------------|------------------|
| L6 vs L5 | −0.064 (0.14) | +0.008 (0.45) |
| L6 vs L0 | **−0.109 (0.018)** | −0.026 (0.026) |
| L6 vs E[R] | **−0.154 (0.015)** | **−0.177 (0.000)** |

**Takeaway (L6):** Dropping the 512-d features removes the Phase 1 domain cue and **cuts mean R** vs L5/L0 (and vs E[R] 0.749); the DQN does not recover the prior-corrected E[R] rule. Mismanagement stays near L5 and is far below E[R]’s mismanagement. Supports the feature-leak hypothesis for L0–L5’s high ISIC R, without a free lunch on reward once features are removed.
