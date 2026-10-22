# Phase 2 — Cost-sensitive baselines (probs state)

Date: 2026-10-22 (updated). Logs: `results/raw/phase2_baselines/`. Bootstrap: 2000 lesion resamples.

**Reporting.** Deterministic methods: point estimate [95% CI]. RL **primary:** per-seed mean ± SD (each seed scored separately; each seed’s bootstrap CI in `summary.json`). RL **secondary:** labelled **5-seed ensemble** (majority vote) with its own CI. Paired tests vs probs-only DQN: matched seeds (seed *i* vs *i*), or deterministic vs each probs-only seed; report **median p**.

## Setup

- Same lesion-level HAM split (seed 111) and ISIC test (n=1511).
- **Matched family:** CNN, expected-reward, weighted-probs, probs-only DQN (all use CNN probs).
- **Reproduction:** Barata DQN on rescaled features∥probs (ISIC × 10015/5000).
- Malignant mismanagement = true {mel,bcc,akiec} predicted **benign** (malignant↔malignant OK). Same as `metrics.py` / Phase 1 notes.
- Benign false alarm = true benign predicted malignant.

### Weight tuning (b)

Exhaustive grid (not sweeps). Malignant {akiec,bcc,mel} ∈ `{0.5,1,2,4,8,16,32}`; benign ∈ `{0.5,1,2}` → **27 783 configurations** (was 10 125 when malignant stopped at 8).

Previous optimum sat on the grid edge (`mel=8`). After extending: optimum **moves** to  
`akiec=4, bcc=0.5, bkl=0.5, df=0.5, mel=16, nv=2, vasc=0.5`.  
Val mean reward **0.896** (HAM cached probs). Test mean reward **0.548** — the gap is the **HAM→ISIC domain shift**, not overfitting to test (weights were chosen on HAM val only).

## ISIC test — PRIMARY

| Method | Bacc | MEL sens | BCC sens | Mean reward | Malig. mismanage | Benign false alarm |
|--------|------|----------|----------|-------------|------------------|--------------------|
| CNN | 0.778 [0.742, 0.814] | 0.614 [0.538, 0.683] | 0.796 [0.712, 0.875] | 0.630 [0.524, 0.732] | 0.218 [0.174, 0.268] | 0.087 [0.071, 0.103] |
| Expected reward | 0.787 [0.750, 0.822] | 0.731 [0.665, 0.796] | 0.806 [0.725, 0.882] | 0.638 [0.535, 0.749] | 0.140 [0.102, 0.178] | 0.137 [0.118, 0.157] |
| Weighted probs | 0.753 [0.715, 0.789] | 0.895 [0.847, 0.937] | 0.710 [0.616, 0.800] | 0.548 [0.432, 0.668] | 0.055 [0.032, 0.082] | 0.242 [0.218, 0.266] |
| Probs-only DQN (per-seed) | 0.727 ± 0.011 | 0.813 ± 0.017 | 0.720 ± 0.026 | 0.606 ± 0.022 | 0.116 ± 0.005 | 0.176 ± 0.008 |
| Barata rescaled DQN (per-seed) | 0.755 ± 0.007 | 0.808 ± 0.036 | 0.778 ± 0.012 | 0.703 ± 0.023 | 0.123 ± 0.025 | 0.154 ± 0.019 |

## SECONDARY — 5-seed ensemble (majority vote)

| Method | Bacc | MEL | Mean reward | Malig. mismanage |
|--------|------|-----|-------------|------------------|
| Probs-only DQN ensemble | 0.725 [0.685, 0.763] | 0.807 [0.746, 0.864] | 0.595 [0.482, 0.713] | 0.117 [0.083, 0.153] |
| Barata rescaled ensemble | 0.761 [0.722, 0.798] | 0.807 [0.747, 0.864] | 0.721 [0.616, 0.831] | 0.121 [0.084, 0.157] |

## Paired bootstrap vs probs-only DQN (median over matched seeds)

diff = method − probs-only seed; **median p** across seeds:

| Method | Bacc (med Δ, med p) | MEL | Mean reward | Malig. mismanage |
|--------|---------------------|-----|-------------|------------------|
| CNN | +0.050, p=0.000 | −0.205, p=0.000 | +0.020, p=0.660 | +0.101, p=0.000 |
| Expected reward | +0.058, p=0.000 | −0.088, p=0.000 | +0.028, p=0.453 | +0.023, p=0.191 |
| Weighted probs | +0.025, p=0.006 | +0.076, p=0.000 | −0.062, p=0.108 | −0.062, p=0.000 |
| Barata rescaled | +0.026, p=0.016 | −0.018, p=0.370 | +0.112, p=0.004 | +0.010, p=0.213 |

## Takeaway

Extending the weight grid moves the optimum off the old `mel=8` edge to `mel=16`: lower malignant mismanagement on test, but **worse** mean reward than probs-only DQN (val looks strong because it is HAM). Expected-reward remains a strong simple competitor on reward. Barata rescaled DQN still leads on mean reward. Matched yardstick for Phase 3+.
