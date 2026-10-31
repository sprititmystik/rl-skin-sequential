# Phase 3b / 3c / 3d — OOF unc/refer DQN

Date: 2026-10-24 (v1) / 2026-10-31 (v2 calibrated+Huber; v3 prior+MSE — **gate FAIL**).  
**Phase 1 reproduction trainer untouched** (`train_onestep_dqn.py` + Skin_RL TD quirk).

Versions: **v1** uncalibrated OOF + Huber · **v2 (Huber + temperature)** = Phase 3c · **v3 (MSE + prior-only)** = Phase 3d (stopped at stronger sanity gate).

## TD target (important)

| Trainer | Terminal target | Used for |
|---------|-----------------|----------|
| Phase 1 / Skin_RL | `(r+γ maxQ')(1−d) − d` → **forced −1** when done | Reproduction only |
| Phase 3+ `train_onestep_dqn_v2.py` | `r + γ maxQ'(1−d)` → **y = r** when done | All OOF DQNs below |

Phase 3 episodes are **one lesion** (`n_patients=1`), so every transition is terminal — the Skin_RL quirk would wipe the table reward. Tests: `tests/test_td_target.py`.

---

## v1 (uncalibrated) — kept for comparison

Features: `features/oof/`. Eval: `results/raw/phase3_oof_eval/`.  
Trainer settings (v1): lr 0.025, ε 0.2→0.1 over 100k frames, update every 4, 15k episodes, val every 50.

### Matched non-RL baselines (OOF probs, uncalibrated)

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

### RL (per-seed mean ± SD; standard TD; checkpoint = val reward)

| Method | Bacc | MEL | Mean R | Malig. mism. | Refer |
|--------|------|-----|--------|--------------|-------|
| Probs-only DQN | 0.583 ± 0.042 | 0.450 ± 0.085 | 0.468 ± 0.070 | 0.358 ± 0.037 | 0 |
| Unc+refer DQN (r=−1) | 0.519 ± 0.040 | 0.436 ± 0.055 | 0.497 ± 0.041 | 0.302 ± 0.020 | 0.065 ± 0.030 |

#### Refer-reward sensitivity (same architecture)

| Refer R | Bacc | Mean R | Malig. mism. | Refer rate |
|---------|------|--------|--------------|------------|
| −1 (primary) | 0.519 ± 0.040 | 0.497 ± 0.041 | 0.302 ± 0.020 | 0.065 ± 0.030 |
| −0.5 | 0.461 ± 0.069 | 0.526 ± 0.040 | 0.269 ± 0.019 | 0.126 ± 0.030 |
| 0 | 0.404 ± 0.029 | **0.612 ± 0.035** | **0.195 ± 0.024** | 0.223 ± 0.036 |

### Paired tests (median p over matched seeds) — v1

Vs **probs-only DQN**: unc+refer improves mismanagement (median p≈0) and mean reward (median p≈0.05).  
Vs **(b) entropy→expected-reward**: unc+refer higher mean reward (median ΔR≈+0.31, p≈0) but **worse** mismanagement than the aggressive refer rule.

### Takeaway (v1)

OOF CNN and weighted-probs remain strongest on reward/bacc. One-step DQN with corrected TD still does not beat them on this OOF state; softer refer rewards increase refer rate and cut mismanagement at the cost of bacc. Expected-reward rule under-performed on uncalibrated probs (mean R 0.283) — symptom of class-prior mismatch → motivates calibration below.

---

## v2 (Huber + temperature) — Phase 3c (`features/oof_cal/`)

Raw OOF kept at `features/oof/`. Script: `scripts/calibrate_oof.py`; report: `results/raw/phase3c_calibration/calibration_report.json`. Eval: `results/raw/phase3c_cal_eval/`.  
**Loss:** `F.huber_loss` δ=1 (historical default before Phase 3d).

### Calibration procedure (no CNN retraining)

1. **Prior correction** on RL-train split (lesion-level GroupShuffleSplit, `split_seed=111`): \(p_{\mathrm{adj}}(c) \propto p(c)·π(c)\), \(π\) = class frequencies on HAM RL-train, then renormalise.  
   \(π\): akiec 0.033, bcc 0.051, bkl 0.110, df 0.011, mel 0.110, nv 0.670, vasc 0.015.
2. **Temperature scaling** on \(p_{\mathrm{adj}}\): one \(T\) fit by NLL on RL-train only → **T = 1.208**. Applied to HAM val and ISIC.
3. Entropy recomputed from calibrated probs; MI kept; both standardised with train-split mean/SD.

### Before / after (ECE 15 bins; argmax bacc)

| Stage | Split | ECE | NLL | Argmax bacc |
|-------|-------|-----|-----|-------------|
| Raw | HAM val | 0.0712 | 0.7317 | 0.738 |
| Raw | ISIC | 0.0256 | 0.6337 | 0.770 |
| Prior+T | HAM val | **0.0239** | **0.5337** | 0.641 |
| Prior+T | ISIC | 0.0597 | 0.5441 | 0.636 |

Per-class mean predicted prob vs observed frequency after calibration (HAM val): nv 0.667/0.668, mel 0.129/0.117, bcc 0.055/0.051 — marginals now match. Argmax bacc drops because the prior shifts mass toward nv (expected under proper scoring of a high-prevalence class).

### Trainer hyperparameter change (Phase 3+ only)

Logged change vs v1 (`train_onestep_dqn_v2` configs `phase3c_cal_*`):

| Setting | v1 (uncalibrated) | Phase 3c |
|---------|-------------------|----------|
| Features | `oof` | `oof_cal` |
| Learning rate | 0.025 | **1e−3** |
| Episodes (1 lesion each) | 15 000 | **60 000** |
| ε schedule | 0.2 → 0.1 over 100k frames | **1.0 → 0.05 over first 50%** (30k) |
| Update every | 4 | **1** |
| Val every | 50 | **1000** |

**Sanity gate (HAM val):** probs-only DQN mean R ≥ expected-reward rule on calibrated probs − 0.02.  
Gate: DQN val R **0.531** vs expected-reward val R **0.525** → **PASS**.

### Non-RL + RL on calibrated probs (ISIC; 95% lesion bootstrap / per-seed ±SD)

Weight grid = same original 10 125 configs; best val R 0.543 (`akiec=0.5, bcc=1, bkl=0.5, df=1, mel=1, nv=0.5, vasc=2`).

| Method | Bacc | MEL | BCC | Mean R | Malig. mism. | Benign FA | Refer |
|--------|------|-----|-----|--------|--------------|-----------|-------|
| CNN argmax | 0.636 [0.592, 0.677] | 0.485 | 0.763 | 0.570 | 0.349 | 0.045 | 0 |
| Expected reward | 0.605 [0.562, 0.647] | 0.760 | 0.806 | **0.624** | **0.166** | 0.152 | 0 |
| Weighted probs | 0.652 [0.606, 0.695] | 0.690 | 0.796 | 0.622 | 0.218 | 0.119 | 0 |
| E[R]+refer (−1) | 0.575 | 0.754 | 0.785 | 0.639 | 0.150 | 0.130 | 0.047 |
| E[R]+refer (−0.5) | 0.490 | 0.667 | 0.742 | 0.652 | 0.085 | 0.086 | 0.191 |
| E[R]+refer (0) | 0.386 | 0.538 | 0.634 | 0.733 | 0.029 | 0.047 | 0.360 |
| Entropy matched (−1) | 0.560 | 0.708 | 0.731 | 0.587 | 0.166 | 0.127 | 0.045 |
| Entropy matched (−0.5) | 0.508 | 0.667 | 0.591 | 0.587 | 0.160 | 0.109 | 0.091 |
| Entropy matched (0) | 0.394 | 0.433 | 0.376 | 0.604 | 0.130 | 0.055 | 0.219 |
| Probs-only DQN | 0.589 ± 0.015 | 0.488 ± 0.032 | 0.768 ± 0.010 | 0.527 ± 0.021 | 0.340 ± 0.017 | 0.056 ± 0.002 | 0 |
| Unc+refer DQN (−1) | 0.574 ± 0.014 | 0.426 ± 0.085 | 0.746 ± 0.034 | 0.512 ± 0.040 | 0.321 ± 0.028 | 0.043 ± 0.008 | 0.032 ± 0.025 |
| Unc+refer DQN (−0.5) | 0.522 ± 0.024 | 0.399 ± 0.038 | 0.669 ± 0.068 | 0.518 ± 0.014 | 0.300 ± 0.014 | 0.033 ± 0.007 | 0.080 ± 0.024 |
| Unc+refer DQN (0) | 0.448 ± 0.040 | 0.345 ± 0.032 | 0.660 ± 0.077 | 0.600 ± 0.014 | 0.231 ± 0.016 | 0.025 ± 0.005 | 0.177 ± 0.037 |

Full CIs: `results/raw/phase3c_cal_eval/table_primary.tsv`.

### Matched refer-rate entropy baselines

For each DQN refer setting, τ chosen on HAM val so \(P(H>τ)\) matches the DQN's **val** refer rate (quantile):

| DQN refer R | Val refer (DQN) | τ | Achieved val refer | ISIC refer (entropy) | ISIC refer (DQN) |
|-------------|-----------------|---|--------------------|----------------------|------------------|
| −1 | 0.029 | 1.455 | 0.029 | 0.045 | 0.032 ± 0.025 |
| −0.5 | 0.067 | 1.323 | 0.067 | 0.091 | 0.080 ± 0.024 |
| 0 | 0.150 | 1.097 | 0.150 | 0.219 | 0.177 ± 0.037 |

Plot (τ sweep + DQN seed points): `results/figures/phase3c_mismanagement_vs_refer_rate.png`.

### Paired tests (median p over matched seeds) — calibrated

Vs **probs-only DQN** (a − probs-only):  
- Expected-reward: ΔR ≈ +0.09 (p≈0.07), Δmism ≈ −0.16 (p≈0).  
- Unc+refer (−1): ΔR ≈ −0.03 (p≈0.14), Δmism ≈ −0.02 (p≈0.009).  
- Unc+refer (0): ΔR ≈ +0.08 (p≈0.006), Δmism ≈ −0.10 (p≈0).

Vs **matched-rate entropy baseline** (DQN − entropy):  
- Unc+refer (−1): ΔR ≈ −0.10 (p≈0.07), Δmism ≈ +0.17 (p≈0) — entropy safer at matched rate.  
- Unc+refer (0): ΔR ≈ −0.005 (p≈0.75), Δmism ≈ +0.10 (p≈0).

### Takeaway (v2 / Huber + temperature)

Calibration fixes the broken expected-reward baseline (ISIC R 0.283 → **0.624**). Probs-only DQN cleared the *weak* gate (val R ≥ E[R]−0.02) but **MEL 0.488 / FA 0.056 ≈ CNN argmax**, not E[R] (MEL 0.760) — consistent with Huber δ=1 learning a soft median of table rewards, not the mean. See Phase 3d.

---

## v3 (MSE + prior-only) — Phase 3d — **PASS** (gate corrected)

### Why MSE (decision)

Reward span is −5…+5; Huber δ=1 puts almost all TD errors in the L1 regime → Q tracks a soft **median**, not E[r|s,a]. Unit test `tests/test_huber_vs_mse.py`: two-point r∈{+5,−3} with P(+5)=0.4 → MSE Q ≈ 0.2 (mean); Huber δ=1 Q < −1 (≈ soft median). Phase 3+ default is now `loss: mse`; Phase 1 trainer still uses Huber (Skin_RL fidelity).

### Why drop temperature (decision)

Prior alone: HAM-val ECE 0.071→0.025. Adding T barely helps HAM (0.0246→0.0239) and **hurts ISIC** (0.027→0.060) — ISIC probs are 5-fold averages with a different reliability curve, so a T fit on HAM train over-corrects. Features: `features/oof_prior/` (raw `oof/` and `oof_cal/` kept). Report: `results/raw/phase3d_prior/prior_report.json`.

### Sanity gate (HAM val) — one-sided (spec fix)

**Correct rule:** `DQN val R ≥ E[R] val R − 0.02` **and** action agreement ≥ 0.90.  
The earlier absolute `|ΔR| ≤ 0.02` was a **spec error** (penalises DQN for *beating* E[R] on val).  
**Caveat:** the same val split selects the checkpoint, so DQN val R is **optimistic**.

| | DQN (MSE) | E[R] rule |
|--|-----------|-----------|
| Val mean R | **0.579** | 0.539 |
| Floor (E[R]−0.02) | 0.519 | — |
| Action agreement | **0.947** (≥ 0.90 ✓) | — |
| Val MEL | 0.614 | 0.646 |

**Gate PASS** under the corrected one-sided rule (would have failed the absolute band: \|ΔR\|=0.040).

### ISIC after MSE (probs-only only; non-RL on `oof_prior`)

Eval: `results/raw/phase3d_prior_mse_eval/`. Figure: `results/figures/phase3d_mismanagement_vs_refer_rate.png`.

| Method | Bacc | MEL | BCC | Mean R | Malig. mism. | Benign FA | Refer |
|--------|------|-----|-----|--------|--------------|-----------|-------|
| CNN argmax | 0.636 | 0.485 | 0.763 | 0.570 | 0.349 | 0.045 | 0 |
| Expected reward | 0.618 | **0.719** | 0.796 | **0.626** | 0.199 | 0.130 | 0 |
| Weighted probs | 0.596 | 0.632 | 0.860 | 0.581 | 0.228 | 0.119 | 0 |
| E[R]+refer (−1) | 0.594 | 0.713 | 0.785 | 0.623 | 0.192 | 0.120 | 0.027 |
| E[R]+refer (−0.5) | 0.544 | 0.655 | 0.753 | 0.691 | 0.124 | 0.083 | 0.133 |
| E[R]+refer (0) | 0.451 | 0.538 | 0.699 | 0.759 | 0.062 | 0.052 | 0.278 |
| Probs-only DQN (MSE) | 0.583 ± 0.010 | **0.644 ± 0.042** | 0.761 ± 0.032 | 0.553 ± 0.013 | 0.240 ± 0.025 | **0.117 ± 0.012** | 0 |

MSE moved DQN toward E[R] behaviour (v2 Huber MEL 0.488 / FA 0.056 → v3 MEL 0.644 / FA 0.117; E[R] MEL 0.719 / FA 0.130). Still trails E[R] on ISIC mean R (0.553 vs 0.626) despite higher val R — mild val/test mismatch.

### Confusion (ISIC): E[R] vs probs-only majority vote

Saved: `confusion_expected_reward.json`, `confusion_probs_only_dqn_majority.json`. Melanoma row (true mel → predicted classes): E[R] gets 123/171 mel correct (43→nv); DQN majority 112/171 (53→nv). Same error mode, DQN slightly more conservative on mel.

### Takeaway (v3)

1. Huber-as-default was a real bug for this reward scale; MSE is the right Phase 3+ default.  
2. Temperature on fold-averaged ISIC probs is harmful; prior-only is enough.  
3. One-sided gate PASS; absolute `|ΔR|` was a spec error. Val R is optimistic (checkpoint selection).  
4. Ensemble ISIC still left a DQN−E[R] gap (train/test state mismatch) → Phase 3e per-fold fix.

---

## Phase 3e — per-fold ISIC + unc+refer (MSE, `oof_prior`)

### Train/test state mismatch (fix)

HAM OOF states = **one** fold model; old ISIC = **5-fold average** (softer probs).  
Re-inferred ISIC per fold (same MC T=20 × hflip); prior-corrected → `features/oof_prior/isic_test_folds/`. HAM untouched.  
**Primary** ISIC = average metrics over 5 folds; **secondary** = ensemble row. Bootstrap resamples lesions, keeps all folds.

### DQN vs E[R] gap: does it shrink?

| Eval | E[R] mean R | DQN probs-only mean R | E[R] − DQN |
|------|-------------|------------------------|------------|
| Ensemble (secondary) | 0.626 | 0.553 ± 0.013 | **0.073** |
| Per-fold avg (primary) | 0.491 | 0.472 ± 0.005 | **0.019** |

**Yes — gap shrinks** (0.073 → 0.019). Absolute rewards drop on sharper per-fold states, but the relative DQN−E[R] discrepancy mostly vanishes.

### Primary table (ISIC per-fold avg; 95% lesion bootstrap / seed ±SD)

Eval: `results/raw/phase3e_prior_mse_eval/`. Figure: `results/figures/phase3e_mismanagement_vs_refer_rate.png`.

| Method | Bacc | MEL | BCC | Mean R | Malig. mism. | Benign FA | Refer |
|--------|------|-----|-----|--------|--------------|-----------|-------|
| CNN argmax | 0.617 | 0.456 | 0.710 | 0.425 | 0.361 | 0.071 | 0 |
| Expected reward | 0.631 | 0.680 | 0.768 | 0.491 | 0.202 | 0.159 | 0 |
| Weighted probs | 0.621 | 0.621 | 0.847 | 0.493 | 0.223 | 0.144 | 0 |
| E[R]+refer (−1) | 0.621 | 0.665 | 0.761 | 0.497 | 0.187 | 0.149 | 0.025 |
| E[R]+refer (−0.5) | 0.573 | 0.616 | 0.720 | 0.538 | 0.137 | 0.117 | 0.120 |
| E[R]+refer (0) | 0.500 | 0.531 | 0.658 | 0.629 | 0.089 | 0.086 | 0.249 |
| Entropy matched (−1) | 0.601 | 0.654 | 0.690 | 0.478 | 0.197 | 0.139 | 0.038 |
| Entropy matched (−0.5) | 0.531 | 0.544 | 0.559 | 0.477 | 0.168 | 0.102 | 0.125 |
| Entropy matched (0) | 0.381 | 0.248 | 0.404 | 0.558 | 0.108 | 0.024 | 0.346 |
| Probs-only DQN | 0.614 ± 0.004 | 0.633 ± 0.031 | 0.731 ± 0.020 | **0.472 ± 0.005** | 0.233 ± 0.010 | 0.140 ± 0.007 | 0 |
| Unc+refer (−1) | 0.595 ± 0.015 | 0.566 ± 0.038 | 0.726 ± 0.035 | 0.463 ± 0.011 | 0.228 ± 0.030 | 0.116 ± 0.016 | 0.035 ± 0.012 |
| Unc+refer (−0.5) | 0.554 ± 0.013 | 0.570 ± 0.054 | 0.691 ± 0.038 | 0.503 ± 0.005 | 0.144 ± 0.023 | 0.112 ± 0.009 | 0.131 ± 0.020 |
| Unc+refer (0) | 0.431 ± 0.016 | 0.439 ± 0.060 | 0.665 ± 0.045 | **0.614 ± 0.015** | **0.071 ± 0.012** | 0.063 ± 0.016 | 0.325 ± 0.038 |

Matched τ (HAM val quantile to DQN val refer rate): −1 → τ=1.42 (val refer≈0.035); −0.5 → τ≈1.23; 0 → τ≈0.97 (see `summary.json`).

### Takeaway (3e)

Per-fold ISIC removes most of the spurious DQN−E[R] gap from ensemble softening. Probs-only DQN is now within ~0.02 mean R of E[R] on the primary metric. Soft refer rewards still trade bacc for lower mismanagement / higher R; entropy-matched baselines remain competitive on mismanagement at matched refer rates.

**Ensembling bonus:** 5-fold ensembling gives **+0.135 R** on E[R] (primary per-fold 0.491 → secondary ensemble 0.626) — larger than any RL effect on this state. Figure updated with E[R]+refer θ-sweep alongside entropy τ-sweep; θ matched to DQN val refer rates (`phase3_close_sweeps.json`). Phase 3 closed → Phase 4a.
