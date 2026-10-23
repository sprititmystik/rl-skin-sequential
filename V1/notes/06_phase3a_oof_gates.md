# Phase 3a — OOF ResNet-34 + uncertainty gates

Date: 2026-10-23. Config: `configs/phase3a_oof_resnet34.yaml`. Logs: `results/raw/phase3a_oof_resnet34/`. Features: `features/oof/{ham,isic_test}/bundle.npz` (local, gitignored).

Phase 1 reproduction path (released Skin_RL / Tschandl weights) is **untouched**.

## Training

5-fold `StratifiedGroupKFold` on HAM (`groups=lesion_id`, seed 42). ImageNet ResNet-34 + `Dropout(0.2)` before FC; class-weighted CE; early stop on fold-val bacc. Mean best fold-val bacc **0.739**.

## Inference

HAM: OOF model only. ISIC: average of 5 fold models. Mean probs + predictive entropy + MI from MC dropout (T=20) × hflip TTA.

## Gate checks (`gate_report.json`)

| Check | Result |
|-------|--------|
| HAM OOF bacc | **0.744** |
| ISIC 5-fold ensemble bacc | **0.770** |
| Released model ISIC bacc | **0.778** (paper ref 0.778) |
| Domain AUROC (probs: HAM-OOF vs ISIC) | **0.569 ± 0.014** (target ≈0.6) |
| Domain AUROC (probs + entropy/MI) | **0.671 ± 0.007** (not ≈1 → continue) |
| Uncertainty → CNN error AUROC (HAM) | entropy **0.817**, MI **0.782** |
| Uncertainty → CNN error AUROC (ISIC) | entropy **0.805**, MI **0.775** |

**Verdict:** Gates pass. Domain shift on probs is mild; uncertainty is informative for error. Ready for Phase 3b sequential / refer design — **no RL trained yet**.
