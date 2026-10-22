# Phase 1 report — Reproduce Barata one-step DQN

Date: 2026-10-22 (updated after scale diagnostics). Hardware: Apple M5 Pro, MPS. Env: `rl-skin`.

## Dual baselines (decision)

We keep **both**:

| Role | Method | State | Use |
|------|--------|-------|-----|
| **Reproduction** | Barata one-step DQN | Skin_RL HAM features (already per-part scale) ∥ probs; ISIC features **×(10015/5000)** | Compare to the paper |
| **Matched** | Probs-only one-step DQN | 7 CNN softmax probs only | Baseline for our contributions (same state family) |

See `notes/04_phase1_scale_and_decision.md` for the scale / domain-shift evidence behind this split.

## What we ran

1. CNN features for ISIC 2018 test via ResNet-34 (`third_party/…` @ `333cc28`); initially ÷10015, then rescaled ×(10015/5000) for reproduction eval.
2. One-step DQN (PyTorch port of Skin_RL): `configs/phase1_onestep_dqn.yaml`, 5 seeds, lesion-level HAM split, checkpoint = best val mean reward.
3. Probs-only ablation: `configs/phase1_onestep_dqn_probs_only.yaml`, 5 seeds.

Logs: `results/raw/phase1_onestep_dqn/`, `phase1_onestep_dqn_probs_only/`, `phase1_diagnostics/`.

## Final reproduction table (ISIC test)

Paper “average accuracy” = **balanced accuracy**. CNN MEL/BCC match the paper to three decimals.

| Metric | CNN (ours) | RL rescaled features (5 seeds) | Paper RL | Paper CNN |
|--------|------------|--------------------------------|----------|-----------|
| Balanced accuracy | **0.778** | **0.755 ± 0.007** | 0.792 | 0.778 |
| MEL sensitivity | **0.614** | 0.808 ± 0.036 | 0.795 | 0.614 |
| BCC sensitivity | **0.796** | 0.778 ± 0.012 | 0.871 | 0.796 |
| Mean table reward | 0.630 | 0.703 ± 0.023 | — | — |

Without rescaling, the same checkpoints only reach test bacc **0.647 ± 0.046** (feature-scale bug). Rescaling recovers most of the gap to the paper but not a line match on bacc/BCC.

### Matched probs-only baseline (for later phases)

| Metric | CNN | Probs-only RL |
|--------|-----|---------------|
| Balanced accuracy | 0.778 | 0.727 ± 0.011 |
| MEL sensitivity | 0.614 | 0.813 ± 0.017 |
| BCC sensitivity | 0.796 | 0.720 ± 0.026 |
| Mean table reward | 0.630 | 0.606 ± 0.022 |
| Malignant mismanagement | 0.218 | 0.116 ± 0.005 |

Malignant mismanagement = true {mel,bcc,akiec} predicted **benign** only (malignant↔malignant OK). Same definition as Phase 2 / `metrics.py`.

## Differences explained

1. **Feature scale bug.** Upstream extraction divides by `len(folder)`. HAM ships as part_1 (5000) + part_2 (5015), so cached vectors use divisors ~5000/5015, not 10015. Applying the wrong divisor to ISIC features halved their L2 norms. **Fix for reproduction:** evaluate with ISIC features ×(10015/5000). Per-part divisor check brings extractor↔cache norm ratio to ~1.02 median (`extractor_scale_hypothesis.json`).

2. **Residual domain shift (hypothesis).** Even after rescaling, a linear domain classifier still separates HAM-val from ISIC features (AUROC ≈ 0.999), and our extractor only agrees with cached HAM softmax argmax on ~82% of images while matching the paper’s **test** CNN exactly. **Hypothesis (not fact):** Skin_RL’s HAM cache may be out-of-fold / CV predictions, whereas the released weights are a single all-HAM model. That would leave a residual feature mismatch we cannot remove by scaling alone — hence the separate probs-only matched baseline.

## Implementation differences vs Skin_RL

| Item | Skin_RL / paper | Ours |
|------|-----------------|------|
| Framework | TF 2.8 + Gym | PyTorch |
| Split | image-level `random_state=111` | lesion-level GroupShuffleSplit |
| Q-net / loss / Adam 0.025 / Huber | as paper | same |
| Updates | paper 4 / 8000 | same |
| Done TD target | forced to **−1** when done | same quirk |
| ISIC feature scale | (their pipeline) | ÷10015 then ×(10015/5000) for reproduction |

## Phase 1 status

Reproduction baseline is usable against the paper (rescaled). Matched baseline is probs-only DQN. Phase 2 builds cost-sensitive non-RL baselines on the **probs** state for fair comparison with later agents.
