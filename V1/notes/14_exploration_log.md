# Phase 6 — RL exploration log (selection on HAM val only)

Date opened: 2026-11-21.  
**Hard rule:** every hyperparameter / λ / checkpoint choice is frozen on **HAM validation**. ISIC is evaluated **once per idea** after freeze. Failures stay in this log.

Baselines to beat (already frozen from Phases 4e/4f; do not re-touch those runs):

| Agent | Setting | HAM val | ISIC primary |
|-------|---------|---------|--------------|
| **L5** one-step | features∥prior-corr probs, 60k, MSE | mean R ≈ 1.075; mism ≈ 0.108 | R **0.659±0.018**; mism **0.089±0.013** |
| E[R] (same probs as L4/L5) | analytic | — | R **0.749** |
| **4f-C** sequential | fused, c=0.05, λ=0.1 | net R ≈ 0.617 | net R **0.529±0.009** (gated **0.545**) |

Screening budget: ≤6 ideas × 3 seeds; promote best 1–2 to 5 seeds. Stop after 2 working sessions and report.

---

## Shortlist (awaiting approval — no training yet)

### Idea A — Residual Q on L5 one-step
- **Rationale:** Perfect one-step Q equals E[R]; L5 trails E[R] on ISIC (0.659 vs 0.749) while keeping low mism. Residual Q (Q = ΣpR + g, λ‖g‖²) already lifted sequential ISIC in 4f; same anchor may recover reward without undoing L5 safety.
- **Protocol:** L5 trainer/state; ResidualQNetwork; λ ∈ {0.1, 1.0} chosen on HAM val mean R (seed 0 probes); then seeds 1–2 at chosen λ. Features kept (not L6).
- **HAM selection:** pick λ with highest val mean R; require val mism ≤ L5 val mism + 0.02.
- **Success (ISIC, after freeze):** mean R ≥ L5 + 0.02 **or** mean R ≥ E[R] − 0.02, **and** mism ≤ L5 mism + 0.01.
- **Status:** proposed.

### Idea B — Seed ensemble (no new training)
- **Rationale:** Phase 3e showed ensembling moves E[R] by +0.135 R; averaging 5 L5 (and separately 3× 4f-C) Q-heads is a free, RL-side variance reduction without new optimisation.
- **Protocol:** freeze on HAM val: (i) mean-Q argmax vs (ii) majority vote over seed greedy actions. Pick the better of (i)/(ii) on val mean R (one-step) / val net R (sequential). Apply once to ISIC.
- **Success (ISIC):** one-step ensemble R ≥ L5 + 0.01 **or** mism ≤ L5 − 0.01; sequential (c=0.05) net R ≥ 4f-C + 0.01 **or** net R ≥ gated − 0.005.
- **Status:** proposed.

### Idea C — Train-state fix on Barata one-step (match test-like states)
- **Rationale:** L5 cannot reach E[R]=0.749 because released-model train probs are in-sample/overconfident vs ISIC; OOF matching previously shrank DQN−E[R] to 0.019. Domain rand (4f) helped sequential transfer. Fix the training distribution on Barata’s feature setting.
- **Protocol (two sub-arms, pick one on HAM val before ISIC):**  
  - **C1:** train on **OOF** prior-corrected probs (+ rescaled features if used) with L5 recipe.  
  - **C2:** keep released-model features∥probs but apply 4f-style prior/temp Dirichlet randomisation at train time only.  
  Screen each with 3 seeds; promote the better val arm only.
- **HAM selection:** higher val mean R; val mism ≤ L5 val + 0.02.
- **Success (ISIC):** mean R ≥ L5 + 0.02 **and** mean R ≥ E[R] − 0.03 (same probs used at eval); mism ≤ L5 + 0.01.
- **Status:** proposed.

### Idea D — Conservative / regularised Q for 4f-C (c=0.05)
- **Rationale:** 4f-C is 0.016 below rate-matched gated on ISIC; residual already helps. A CQL-style penalty on Q for unused/illegal actions (or soft push of diagnose heads toward ΣpR) may cut OOD overestimation under shift.
- **Protocol:** start from 4f-C config (domain rand + residual); add α ∈ {0.1, 1.0} CQL-like term chosen on HAM val net R; 3 seeds at chosen α.
- **HAM selection:** val net R ≥ 4f-C val − 0.005; meta request rate within ±0.05 of 4f-C.
- **Success (ISIC):** net R ≥ gated (0.545) **or** net R ≥ 4f-C + 0.015; HAM net R ≥ 4f-C − 0.01.
- **Status:** proposed.

### Idea E — Reward-table sensitivity (robustness, not a new champion)
- **Rationale:** Paper reports alternative reward tables; coursework needs evidence that L5 / 4f gains are not an artefact of one table. Negative or mixed result is still reportable.
- **Protocol:** re-eval frozen L5 + E[R] (and 4f-C if cheap) under Skin_RL alternate tables; if tables require re-train, 3 seeds L5-recipe only, selection on HAM val under that table.
- **Success:** qualitative — L5 still ≤ E[R] on R and ≤ L0 on mism under ≥1 alternate table; log deltas. No claim of beating E[R] required.
- **Status:** proposed (lower priority; run if A–D leave budget).

### Idea F — deferred
Distributional / Dueling / extra Double variants **only if** A–C show a clear value-estimation gap on HAM val (e.g. residual g large and unstable, or ensemble helps a lot but residual fails). Not in the first screening wave.

---

## Screening order (if approved)

1. **B** (eval-only, hours → minutes)  
2. **A** (one-step residual)  
3. **C** (train-state; C1 vs C2 on val)  
4. **D** (sequential conservative)  
5. **E** if time  

Promote: at most two ideas with best HAM-val margin vs their baseline, then 5-seed confirm + single ISIC eval each.

---

## Run log

*(empty until training starts)*
