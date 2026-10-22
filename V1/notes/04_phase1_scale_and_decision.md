# Phase 1 follow-up — scale hypothesis, probs metrics, Phase 2+ decision

Date: 2026-10-22. Logs: `results/raw/phase1_diagnostics/`.

## 1. Scale hypothesis (part folder divisors)

HAM10000 ships as two zips: **part_1 = 5000** images (`ISIC_0024306`…`ISIC_0029305`), **part_2 = 5015** (`ISIC_0029306`…`ISIC_0034320`). Lists saved as `ham_part1_image_ids.txt` / `ham_part2_image_ids.txt`.

Upstream `images_predict_extract.py` does `feature_tensor /= len(feature_tensor)` on the **folder** it was run on. So cached HAM vectors were likely divided by **~5000 / ~5015**, not 10015.

### Extractor check (n=500, seed 0) — `extractor_scale_hypothesis.json`

| Divisor used for “ours” | Norm ratio (ours / cached) mean | median |
|-------------------------|---------------------------------|--------|
| 10015 (previous) | 0.520 | 0.509 |
| **Per-part (5000 / 5015)** | **1.041** | **1.017** |
| part_1 only | 1.052 | — |
| part_2 only | 1.031 | — |

**Yes — the ratio moves to ~1.0** with per-part divisors. Scale hypothesis for **feature norms** is supported.  
Correlation stays imperfect (median **0.776**); argmax agree on probs stays **0.818**.

### Rescale ISIC test ×(10015/5000) — `domain_classifier_rescaled.json`, `checkpoints_on_rescaled_test.json`

| | Original (÷10015) | Rescaled (×2.003) |
|--|-------------------|-------------------|
| Feat L2 mean (ISIC) | 0.0116 | 0.0232 (HAM-val 0.0218) |
| Domain AUROC (512-d) | **1.000** | **0.999 ± 0.001** |
| RL test bacc (5 ckpts) | 0.647 ± 0.046 | **0.755 ± 0.007** |
| RL test MEL sens | 0.883 ± 0.044 | 0.808 ± 0.036 |
| RL test BCC sens | 0.714 ± 0.074 | 0.778 ± 0.012 |
| RL mean reward | 0.472 ± 0.121 | 0.703 ± 0.023 |
| Malignant mismanagement | — | 0.208 ± 0.023 |

Norms align after rescale, but **domain AUROC stays ≈1** (features still linearly separable). Test bacc recovers to **0.755**, not ≈0.78+.

---

## 2. Probs-only DQN — extended test metrics

`probs_only_extended_metrics.json` (5 seeds) vs CNN alone:

| Metric | CNN | Probs-only RL (mean ± std) |
|--------|-----|----------------------------|
| Balanced accuracy | 0.778 | 0.727 ± 0.011 |
| MEL sensitivity | 0.614 | **0.813 ± 0.017** |
| BCC sensitivity | 0.796 | 0.720 ± 0.026 |
| Mean table reward | 0.630 | 0.606 ± 0.022 |
| Malignant mismanagement | 0.218 | **0.116 ± 0.005** |

Definition: true {mel,bcc,akiec} → benign only (malignant↔malignant OK). RL (probs) trades overall/BCC for higher MEL sens and lower malignant mismanagement vs CNN.

---

## 3. Hypothesis: why HAM cache ≠ our extractor on probs (82% argmax)

Our extractor matches the **paper’s ISIC test CNN** MEL/BCC exactly (0.614 / 0.796), but agrees with **cached HAM** softmax argmax on only **~82%** of images (even after correct feature scaling).

**Hypothesis (not established fact):** the Skin_RL `vectorDB.csv` / feature cache for HAM may come from **out-of-fold / cross-validated** CNN predictions (or another training setup), whereas the released `model_last_epoch_34_…ptw` is a single all-HAM model. That would explain:

- exact match to published **external test** CNN numbers with the released weights, and  
- systematic disagreement on **train-set** cached probs/features used by Skin_RL demos.

We have not verified OOF training in their pipeline; treat this as a working hypothesis only.

---

## 4. Decision rule → Phase 2+

Rule: keep 512-d features only if rescaling (i) drops domain AUROC substantially **and** (ii) RL test bacc recovers to ≈0.78+.

| Criterion | Result |
|-----------|--------|
| Domain AUROC drops substantially? | **No** (1.000 → 0.999) |
| RL test bacc ≈0.78+? | **No** (0.755 ± 0.007) |

### Decision: **probs-based state for Phase 2+**

Use CNN softmax probabilities as the core state (later + uncertainty + metadata for sequential agents). Do **not** rely on Skin_RL’s 512-d feature cache or our mismatched re-extraction for main comparisons.

**Why (for the paper):** feature norms were mis-scaled relative to part-wise upstream extraction; even after correcting scale, feature space still shows near-perfect domain separation and RL does not reach CNN/paper balanced accuracy. Probs transfer across HAM↔ISIC (domain AUROC ~0.61) and already show the intended MEL-sensitivity lift with lower malignant mismanagement.
