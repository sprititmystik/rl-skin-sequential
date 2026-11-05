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

## Results

*Filled after runs — `results/raw/phase4f_*/`.*
