# Phase 6 — RL exploration log (selection on HAM val only)

Date opened: 2026-11-21.  
**Hard rule:** every hyperparameter / λ / checkpoint choice is frozen on **HAM validation**. ISIC is evaluated **once per idea** after freeze. Failures stay in this log.  
**Hard stop:** 5 Dec 2026 — report whatever is done.  
**Approved order:** B → A → C → E. **D and F cut.** Stop and report after each idea.

Baselines (frozen; do not re-touch Phase 1–5 runs):

| Agent | Setting | HAM val | ISIC primary |
|-------|---------|---------|--------------|
| **L5** one-step | features∥prior-corr probs, 60k, MSE | mean R ≈ 1.075; mism ≈ 0.108 | R **0.659±0.018**; mism **0.089±0.013** |
| E[R] (same probs as L4/L5) | analytic | — | R **0.749** |
| **4f-C** sequential | fused, c=0.05, λ=0.1 | net R ≈ 0.617 | net R **0.529±0.009** (gated **0.545**) |

Screening: 3 seeds; promote ≤2 to 5 seeds. If A and C both pass HAM val, may screen **A+C** as one extra (counts toward ≤2 promoted).

---

## Approved shortlist

### Idea B — Seed ensemble (no new training)
- **Rationale:** Phase 3e ensembling moved E[R] a lot; mean-Q / majority over frozen seeds is free variance reduction.
- **Protocol:** On HAM val pick (i) mean-Q argmax vs (ii) majority vote. Freeze winner. ISIC once for L5 (5 seeds) and 4f-C c=0.05 (3 seeds).
- **Success (ISIC):** L5: R ≥ L5+0.01 **or** mism ≤ L5−0.01. 4f-C: net R ≥ 4f-C+0.01 **or** net R ≥ gated−0.005.
- **Status:** **PASS** (both arms).

### Idea A — Residual Q on L5 one-step
- **Rationale:** Anchor Q to E[R] via residual; may recover reward without undoing L5 mismanagement.
- **Protocol:** L5 trainer/state (features kept); ResidualQ; λ ∈ {0.1, 1.0} on HAM val (seed 0); seeds 1–2 at chosen λ.
- **Guard:** Also report action agreement with E[R] and mean |g_θ| on ISIC. If agreement ≥ 0.98 → record as **"collapsed to the analytic rule"**, not a success (large λ ≈ formula, not RL).
- **HAM selection:** max val mean R; val mism ≤ L5 val mism + 0.02.
- **Success (ISIC):** mean R ≥ L5+0.02 **or** ≥ E[R]−0.02, **and** mism ≤ L5+0.01, **and** agreement with E[R] < 0.98.
- **Status:** **FAIL** (ISIC mism ↑); HAM val gate passed; not collapsed.

### Idea C — Prior/temp randomisation on released-model L5 states
- **Rationale:** Train/test state mismatch (overconfident in-sample released probs vs ISIC). Keep **same CNN/probs as L5 and the 0.749 rule** (like-for-like). OOF variant **skipped** (Phase 3 already).
- **Protocol:** L5 recipe; train-only 4f-style reweight: \(w\sim\mathrm{Dirichlet}(20\pi)\), \(T\sim U(0.7,1.4)\), \(p'\propto(p\cdot w/\pi)^{1/T}\); features unperturbed. Eval without rand. 3 seeds.
- **HAM selection:** val mean R ≥ L5−ε with mism ≤ L5 val+0.02; freeze before ISIC.
- **Success (ISIC):** R ≥ L5+0.02 **and** R ≥ E[R]−0.03; mism ≤ L5+0.01.
- **Status:** **FAIL** (ISIC); HAM val gate passed → triggers A+C screen.

### Idea A+C (conditional)
Only if **both** A and C pass HAM-val gates. One combined screen; counts toward ≤2 promoted.

### Idea E — Reward-table sensitivity (if time after A–C)
- L0 vs L5 under **one** alternative table derived from Fig. 1a (softer MEL off-diagonals; Methods note that reward modifications caused only minor changes). 3 seeds each.
- **Status:** **DONE** (pattern holds).

### Cut
- **D** (CQL on 4f-C): 0.016 gated gap within seed noise; overlaps residual already tested in 4f.
- **F** (dist/dueling): deferred permanently for this phase.

---

## Run log

### 2026-11-21 — Idea B
Eval-only ensemble of `phase4e_L5` (5) and `phase4f_c_c0p05` (3). Full: `results/raw/phase6_idea_b_ensemble/summary.json`.

| Arm | HAM freeze | ISIC | vs threshold | Result |
|-----|------------|------|--------------|--------|
| L5 | majority (val R 1.087 > mean-Q 1.080) | R **0.670**, mism 0.088 | ≥ L5+0.01 (0.669) | **PASS** |
| 4f-C c=0.05 | mean-Q (val netR 0.618 > maj 0.607) | net R **0.544** | ≥ gated−0.005 (0.540); also ≥ 4fC+0.01 | **PASS** |

Note: 4f-C ensemble reaches ~gated (0.545) within 0.001. L5 ensemble +0.011 R vs single-seed mean; still ≪ E[R] 0.749.

### 2026-11-21 — Idea A
Residual Q on L5; λ chosen on HAM val only; ISIC once. Full: `results/raw/phase6_idea_a_residual_l5/summary.json`.

| Item | Value |
|------|-------|
| λ (HAM) | **0.1** (scores 0.1→1.099, 1.0→1.084; both mism-eligible) |
| HAM val | R 1.082, mism 0.126 ≤ ceiling 0.128 → gate **PASS** |
| ISIC R | **0.683±0.026** (≥ L5+0.02 ✓; still < E[R]−0.02) |
| ISIC mism | **0.127±0.012** (need ≤ 0.099) ✗ |
| E[R] agreement | 0.870 (< 0.98 → not collapsed) |
| mean \|g\| | 0.355 |
| **Success** | **FAIL** (reward up, mismanagement worse than L5) |

### 2026-11-21 — Idea C
Domain rand on released-model L5 states. Full: `results/raw/phase6_idea_c_domainrand_l5/summary.json`.

| Item | Value |
|------|-------|
| HAM val | R 1.087, mism 0.121 → gate **PASS** |
| ISIC R | **0.664±0.012** (need ≥0.679 and ≥0.719) ✗ |
| ISIC mism | **0.104±0.012** (need ≤0.099) ✗ |
| **Success** | **FAIL** (no lift vs L5 toward E[R]) |

### 2026-11-21 — Idea A+C (conditional screen)
Both A and C passed HAM val → combined residual+domainrand; λ re-chosen on HAM under combined training. Full: `results/raw/phase6_idea_ac_residual_domainrand/summary.json`.

| Item | Value |
|------|-------|
| λ | **0.1** (only eligible under mism ceiling) |
| HAM val | R 1.079, mism **0.134** > ceiling 0.128 → gate **FAIL** |
| ISIC R | **0.707±0.015** (highest of A/C/A+C; still < E[R] 0.749) |
| ISIC mism | **0.130±0.009** (worse than L5) |
| E[R] agreement | 0.880; \|g\| 0.327; not collapsed |
| **Success** | **FAIL** |

### Promotion
Only **Idea B** met pre-registered ISIC success (L5 majority ensemble; 4f-C mean-Q ensemble). A/C/A+C all failed ISIC (mostly mism↑ or no R lift to E[R]). No further 5-seed promotion beyond B’s existing seeds.

### 2026-11-21 — Idea E
Soft-MEL table (`DIAGNOSIS_REWARD_TABLE_SOFT_MEL`). Full: `results/raw/phase6_idea_e_reward_sensitivity/summary.json`.

| Recipe | ISIC R | mism | E[R] (same probs) |
|--------|--------|------|-------------------|
| L0 | 0.899±0.023 | 0.104±… | 0.856 |
| L5 | 0.885±0.014 | **0.076** | 0.932 |

Δ(L5−L0): R **−0.014**, mism **−0.028**. L5 ≤ E[R] on R; L5 mism ≤ L0. Same qualitative pattern as the main ladder under Fig. 1a.

---

## Session summary (2026-11-21)

| Idea | HAM | ISIC success | Headline |
|------|-----|--------------|----------|
| **B** | freeze majority / mean-Q | **PASS** | L5 ens R 0.670; 4f-C ens netR 0.544 ≈ gated |
| **A** | λ=0.1 gate PASS | **FAIL** | R 0.683 but mism 0.127; agree 0.87 (not collapsed) |
| **C** | gate PASS | **FAIL** | R 0.664 ≪ E[R]; mism 0.104 |
| **A+C** | gate FAIL | **FAIL** | R 0.707 best of RL screens; mism 0.130 |
| **E** | — | robustness OK | L5 still cuts mism vs L0 under soft-MEL table |

**Honest takeaway:** Free seed ensembling (B) is the only pre-registered win — 4f-C ensemble essentially ties gated. Residual / domain-rand (A/C/A+C) raise or trade reward for worse mismanagement and do not reach E[R]=0.749 without collapsing to it. Train/test mismatch remains the binding constraint for one-step released-model DQN.
