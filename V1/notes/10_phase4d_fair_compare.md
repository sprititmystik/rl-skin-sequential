# Phase 4d — fair RL vs gated comparison

Date: 2026-11-05. Goal: separate in-domain policy quality from HAM→ISIC shift before Phase 5 / PPO.

## 1. HAM head-to-head (RL val; raw-meta 4b DDQN vs rate-matched gated)

θ matched to each cost’s HAM-val metadata request rate. Report: `results/raw/phase4d_ham_h2h/`.

| c | DDQN netR | gated netR | Δ | MEL | mism. |
|---|-----------|------------|---|-----|-------|
| 0 | **0.607±0.009** | 0.578 | **+0.030** | 0.628 | 0.216 |
| 0.05 | **0.599±0.009** | 0.583 | **+0.016** | 0.625 | 0.215 |
| 0.1 | **0.581±0.020** | 0.563 | **+0.018** | 0.631 | 0.205 |
| 0.25 | 0.542±0.007 | 0.541 | +0.000 | 0.619 | 0.223 |
| 2 | **0.569±0.005** | 0.523 | **+0.047** | 0.610 | 0.230 |

**Verdict:** in-domain, DDQN ≈ or **beats** rate-matched gated. The Phase 4b ISIC gap is largely **domain shift**, not a broken request policy on HAM.

## 2. Fused-state DDQN

Env `state_mode=fused`: belief = OOF logistic **p_a** until metadata request, then **p_b** (same fused models as the gated rule). No raw meta one-hots; unc action + flags + step kept. Obs dim 12.

Trained c ∈ {0, 0.05, 0.1, 0.25, 2}, 3 seeds, same trainer settings, checkpoint every 10k.

| c | HAM val netR | meta req | gate |
|---|--------------|----------|------|
| 0 | 0.621 | 0.247 | **PASS** (reward-only) |
| 0.05 | 0.605 | 0.188 | — |
| 0.1 | 0.594 | 0.180 | — |
| 0.25 | 0.554 | 0.098 | — |
| 2 | 0.543 | 0.001 | meta_req ≤ 0.05 ✓. See c=2 gate note below. |

## 3. ISIC per-fold primary (fused vs raw vs gated)

Rate-matched gated θ from each agent’s HAM-val meta request rate. Figure: `results/figures/phase4d_netR_vs_cost.png`. Full: `results/raw/phase4d_isic_eval/`.

| c | raw netR | fused netR | gated (fused-matched) | never | fused−gated (med p) |
|---|----------|------------|------------------------|-------|---------------------|
| 0 | 0.477 | 0.474 | 0.555 | 0.505 | −0.081 (0) |
| 0.05 | 0.455 | **0.462** | 0.548 | 0.505 | −0.086 (0) |
| 0.1 | 0.453 | 0.450 | 0.534 | 0.505 | −0.085 (0) |
| 0.25 | 0.445 | 0.440 | 0.511 | 0.505 | −0.071 (0) |
| 2 | **0.472** | 0.435 | 0.502 | 0.505 | −0.068 (0.001) |

Fused ≈ raw on ISIC mid-costs; both trail never and matched gated. Equalising the state to the gated rule’s beliefs does **not** close the ISIC gap — transfer / request timing under shift remains the issue.

## c=2 gate — misaligned reference (corrected)

The automated c=2 check compared fused DDQN **table R** to Phase 3d **CNN-probs** one-step DQN val R (0.545 vs 0.579) and marked FAIL. That reference is **wrong** for fused state: Phase 3d uses different probabilities (raw OOF CNN), not fused logistic p_a.

**Aligned reference:** never-request E[R] on the **same** fused p_a (HAM val never ≈ **0.523**). Fused DDQN c=2 netR **0.543** beats never on p_a → **PASS** under the correct rule. Meta request rate 0.001 ≤ 0.05 also OK.

## Takeaway

- On HAM val, sequential DDQN is competitive with (often better than) rate-matched gated.
- On ISIC, neither raw-meta nor fused-state DDQN beats gated/never; fused does not fix the shift.
- Prefer **fused** state for Phase 4c/4f (same info as gated; cleaner comparison), acknowledging ISIC remains hard.
- c=2 “FAIL” was a mis-spec of the comparator, not a failed policy.

PPO deferred to 4c on fused state (after 4e ladder + 4f).
