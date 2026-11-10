# Phase 4f — shift-robust sequential agent (PRE-REGISTERED before runs)

Date: 2026-11-05. **No training results here at pre-registration.** Runs only after Phase 4e completes.

## Setting

- Env: fused-state sequential DDQN (Phase 4d): belief p_a → p_b on metadata request; unc action kept.
- Costs: c ∈ {0.05, 0.1, 0.25}; **3 seeds** each; same base trainer as 4d (150k ep, ckpt 10k, resume).
- One job at a time.

## Arms

| Arm | Description |
|-----|-------------|
| **A** | Domain randomisation (train only) |
| **B** | Residual Q |
| **C** | A + B |

### (A) Domain randomisation

Each training episode: draw class-prior reweighting \(w \sim \mathrm{Dirichlet}(\alpha \pi_{\mathrm{HAM}})\) with \(\alpha=20\), temperature \(T \sim U(0.7, 1.4)\). Apply consistently to p_a and p_b:

\[
p' \propto \bigl(p \cdot w / \pi_{\mathrm{HAM}}\bigr)^{1/T},\quad \text{renormalise.}
\]

Resample episode class \(\sim \mathrm{Categorical}(w)\), then pick a train lesion of that class uniformly. **Evaluation unchanged** (no randomisation).

### (B) Residual Q

For diagnose actions \(a < 7\): \(Q(s,a) = \sum_c p(c)\,R[c,a] + g_\theta(s)_a\) with L2 penalty \(\lambda\|g\|^2\), \(\lambda \in \{0.1, 1\}\) chosen on HAM val. Request/refer Q fully learned. Same trainer otherwise.

**λ pick:** per (arm, c), train seed 0 at both λ; keep higher HAM-val net R; train seeds 1–2 at that λ.

### (C) A + B together

## Primary success (pre-registered)

- **Primary metric:** ISIC per-fold mean **net R** vs rate-matched gated (θ from agent HAM-val metadata request rate).
- **Success:** ISIC net R **≥ gated** **and** HAM-val net R **no worse than −0.01** vs Phase 4d fused DDQN at the same c.

## Reporting

ISIC per-fold primary + HAM val for A/B/C vs 4d fused DDQN, gated (rate-matched), never/always; paired tests; points on net-R-vs-cost figure.

## Results (filled after runs)

Figure: `results/figures/phase4f_netR_vs_cost.png`. Full: `results/raw/phase4f_eval/summary.json`.  
λ choices (HAM val): B c=0.05 → 1.0; B c=0.1/0.25 → 0.1; C c=0.05/0.25 → 0.1; C c=0.1 → 1.0.

### Primary (ISIC mean net R ± SD, 3 seeds) vs rate-matched gated

| c | Arm | ISIC net R | gated | meta rate | HAM net R | 4d HAM | success |
|---|-----|------------|-------|-----------|-----------|--------|---------|
| 0.05 | A | 0.485±0.014 | 0.542 | 0.239 | 0.603±0.010 | 0.605 | **FAIL** (ISIC < gated; HAM OK) |
| 0.05 | B | 0.520±0.006 | 0.543 | 0.241 | 0.612±0.001 | 0.605 | **FAIL** |
| 0.05 | C | 0.529±0.009 | 0.545 | 0.176 | 0.617±0.003 | 0.605 | **FAIL** |
| 0.1 | A | 0.479±0.019 | 0.533 | 0.189 | 0.597±0.009 | 0.594 | **FAIL** |
| 0.1 | B | 0.497±0.033 | 0.532 | 0.193 | 0.593±0.011 | 0.594 | **FAIL** |
| 0.1 | C | 0.517±0.021 | 0.532 | 0.198 | 0.606±0.012 | 0.594 | **FAIL** |
| 0.25 | A | 0.482±0.014 | 0.511 | 0.110 | 0.582±0.021 | 0.554 | **FAIL** |
| 0.25 | B | 0.455±0.004 | 0.504 | 0.159 | 0.575±0.016 | 0.554 | **FAIL** |
| 0.25 | C | 0.480±0.010 | 0.511 | 0.103 | 0.592±0.005 | 0.554 | **FAIL** |

Refs (ISIC): never net R = 0.505; always = 0.408 / 0.358 / 0.208 at c=0.05/0.1/0.25.  
4d fused ISIC: 0.462 / 0.450 / 0.440 at the same costs.

### Pre-registered success

**No arm passes.** All nine (arm × c) keep HAM within −0.01 of 4d fused, but **none** reach rate-matched gated on ISIC. Best ISIC lift vs 4d is arm **C at c=0.05** (0.529 vs 0.462) and still ~0.016 below gated (0.545). Domain rand alone (A) helps least on ISIC; residual / A+B help more at low cost, but the shift gap to gated remains.

### Takeaway

Shift-robust training (prior/temp rand + residual Q) improves ISIC net R over Phase 4d fused DDQN at matched costs, without hurting HAM, but does **not** close the pre-registered gap to the rate-matched gated rule on ISIC.
