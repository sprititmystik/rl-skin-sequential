# Phase 2 — Cost-sensitive baselines (probs state)

Date: 2026-10-22. Logs: `results/raw/phase2_baselines/`. Bootstrap: 2000 lesion resamples, seed 0. RL rows use **majority vote** over 5 seeds.

## Setup

- Same lesion-level HAM split (seed 111) and ISIC test (n=1511).
- **Matched family:** CNN, expected-reward, weighted-probs, probs-only DQN (all use CNN probs).
- **Reproduction:** Barata DQN on rescaled features∥probs (ISIC × 10015/5000).
- Malignant mismanagement = true {mel,bcc,akiec} predicted **benign** (malignant↔malignant OK).
- Benign false alarm = true benign predicted malignant.

### Weight tuning (b)

Grid: malignant classes {akiec,bcc,mel} ∈ `{0.5,1,2,4,8}`; benign ∈ `{0.5,1,2}`.  
**10 125 sweeps.** Best val mean reward **0.889**; weights  
`akiec=4, bcc=1, bkl=0.5, df=1, mel=8, nv=2, vasc=0.5`.

## ISIC test — estimate [95% CI]

| Method | Bacc | MEL sens | BCC sens | Mean reward | Malig. mismanage | Benign false alarm |
|--------|------|----------|----------|-------------|------------------|--------------------|
| CNN | 0.778 [0.742, 0.814] | 0.614 [0.538, 0.683] | 0.796 [0.712, 0.875] | 0.630 [0.524, 0.732] | 0.218 [0.174, 0.268] | 0.087 [0.071, 0.103] |
| Expected reward | 0.787 [0.750, 0.822] | 0.731 [0.665, 0.796] | 0.806 [0.725, 0.882] | 0.638 [0.535, 0.749] | 0.140 [0.102, 0.178] | 0.137 [0.118, 0.157] |
| Weighted probs | 0.775 [0.737, 0.811] | 0.830 [0.776, 0.884] | 0.785 [0.699, 0.866] | 0.663 [0.553, 0.777] | 0.088 [0.058, 0.119] | 0.185 [0.163, 0.207] |
| Probs-only DQN | 0.725 [0.685, 0.763] | 0.807 [0.746, 0.864] | 0.710 [0.615, 0.795] | 0.595 [0.482, 0.713] | 0.117 [0.083, 0.153] | 0.177 [0.155, 0.199] |
| Barata rescaled DQN | 0.761 [0.722, 0.798] | 0.807 [0.747, 0.864] | 0.785 [0.699, 0.867] | 0.721 [0.616, 0.831] | 0.121 [0.084, 0.157] | 0.151 [0.131, 0.171] |

## Paired bootstrap vs probs-only DQN (diff = method − probs-only)

From `summary.json` (estimate [CI], p):

| Method | Bacc | MEL | Mean reward | Malig. mismanage |
|--------|------|-----|-------------|------------------|
| CNN | +0.053 [0.028, 0.079] p=0.000 | −0.193 [−0.256, −0.138] p=0.000 | +0.035 [−0.068, 0.134] p=0.515 | +0.101 [0.061, 0.144] p=0.000 |
| Expected reward | +0.062 [0.037, 0.087] p=0.000 | −0.076 [−0.118, −0.039] p=0.000 | +0.043 [−0.027, 0.116] p=0.257 | +0.023 [−0.007, 0.051] p=0.159 |
| Weighted probs | +0.050 [0.032, 0.071] p=0.000 | +0.023 [−0.000, 0.053] p=0.142 | +0.068 [0.018, 0.123] p=0.004 | −0.029 [−0.056, −0.003] p=0.026 |
| Barata rescaled | +0.036 [0.013, 0.060] p=0.002 | 0.000 [−0.043, 0.043] p=1.000 | +0.126 [0.058, 0.193] p=0.000 | +0.003 [−0.029, 0.034] p=0.911 |

## Takeaway

On the **probs** state, the tuned weighted-argmax baseline already beats probs-only DQN on mean reward and malignant mismanagement (paired tests). Expected-reward is a strong simple competitor. Barata rescaled DQN still leads on mean reward among listed methods. This is the matched yardstick for Phase 3+.
