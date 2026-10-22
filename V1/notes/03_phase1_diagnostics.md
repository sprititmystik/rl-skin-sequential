# Phase 1 diagnostics — val→test collapse

Date: 2026-10-22. All numbers from logged runs under `results/raw/`.

## Collapse (from `phase1_onestep_dqn`)

| Model | Val bacc | Test bacc | Δ |
|-------|----------|-----------|---|
| CNN | 0.813 | 0.778 | −0.035 |
| RL (features∥probs) | 0.859 ± 0.012 | **0.647 ± 0.046** | **≈ −0.21** |

Paper comparison (balanced accuracy): ours **0.647** vs paper RL **0.792**.  
(Paper’s “77.8% average accuracy” = CNN balanced accuracy; our CNN test bacc = **0.778**.)

---

## 2a. Feature / prob distribution (HAM-val vs ISIC-test)

Logged: `results/raw/phase1_diagnostics/feature_shift.json`

| | HAM-val (n=2050) | ISIC-test (n=1511) |
|--|------------------|--------------------|
| Feat L2 norm mean±std | **0.0218 ± 0.0038** | **0.0116 ± 0.0025** |
| Max CNN prob mean±std | 0.865 ± 0.162 | 0.862 ± 0.177 |
| Entropy (bits) mean±std | 0.520 ± 0.487 | 0.520 ± 0.555 |

CNN probs look similar across domains. **512-d features are ~1.9× smaller in L2 norm on ISIC test** than on HAM-val (same `feature_divisor=10015` recipe).

## 2b. Domain classifier (5-fold CV AUROC)

Logged: `results/raw/phase1_diagnostics/domain_classifier.json`

| Input | AUROC mean ± std |
|-------|------------------|
| 512-d features | **1.000 ± 0.000** (all folds 1.0) |
| 7-d CNN probs | 0.610 ± 0.030 |

**Strong feature-space shift** (near-perfect domain separation). Probs-only domain signal is mild.

## 2c. Probs-only ablation (state = 7 CNN probs)

Config: `configs/phase1_onestep_dqn_probs_only.yaml`  
Logs: `results/raw/phase1_onestep_dqn_probs_only/` — 5 seeds, same budget as Phase 1.

| | Val bacc | Test bacc | Test MEL | Test BCC |
|--|----------|-----------|----------|----------|
| Full state (Phase 1) | 0.859 ± 0.012 | 0.647 ± 0.046 | 0.883 ± 0.044 | 0.714 ± 0.074 |
| **Probs only** | 0.836 ± 0.005 | **0.727 ± 0.011** | 0.813 ± 0.017 | 0.720 ± 0.026 |

Test bacc **recovers** (+0.08 vs full state) and variance shrinks. Still below CNN test bacc (0.778) and paper RL (0.792).  
**Conclusion:** the 512-d features are a major part of the collapse; not the whole story.

Final ε (all seeds): **0.185**.

---

## 3. Extractor vs Skin_RL cache (~500 HAM images)

Logged: `results/raw/phase1_diagnostics/extractor_vs_cache.json`

| Check | Value |
|-------|-------|
| Feature correlation mean / median | 0.686 / 0.776 |
| Norm ratio (ours / cached) mean / median | **0.520 / 0.509** |
| Feature MAE | 0.00040 |
| Prob MAE | 0.0555 |
| Argmax agree | 0.818 |

**Do not match almost exactly.** Same divisor (10015) and TTA grid, but norms are ~½ of the cache and correlations are imperfect — likely **torchvision / preprocessing drift** vs the `torchvision0_3` weights era. So ISIC features from our extractor are not guaranteed to sit on the same manifold as the Skin_RL HAM train vectors (consistent with AUROC=1).

---

## 4. Budget sensitivity (4× episodes)

Config: `configs/phase1_onestep_dqn_600ep.yaml` — seed 0 only, full state.  
Logs: `results/raw/phase1_onestep_dqn_600ep/`

| | 150 ep (seed 0, Phase 1) | 600 ep (seed 0) |
|--|--------------------------|-----------------|
| Val bacc | 0.866 | 0.878 |
| Test bacc | 0.695 | **0.678** |
| Test MEL | 0.848 | 0.871 |
| Test BCC | 0.785 | 0.624 |
| Final ε | 0.185 | **0.140** |

Longer training does **not** fix test bacc (slightly worse on this seed). Under-training is unlikely to be the main cause.

---

## 5. Inherited Skin_RL target quirk

Documented in `notes/02_phase1_report.md` differences table: when `done=1`, TD target is forced to **−1** via `(r + γ max Q′)(1−d) − d`. We keep this for fidelity.

---

## Bottom line

1. Compare RL to paper on **balanced accuracy** (0.647 vs 0.792).  
2. Collapse is largely a **feature distribution shift** (AUROC 1.0; norms ~2× off); CNN probs transfer much better.  
3. Our extractor **does not** reproduce the Skin_RL feature cache closely.  
4. Probs-only helps a lot; 4× budget does not.

**Implication for Phase 2+:** prefer states that do not rely on mismatched 512-d caches (probs ± metadata ± uncertainty), or re-extract **both** HAM and ISIC features with one modern pipeline before trusting feature-based DQN.
