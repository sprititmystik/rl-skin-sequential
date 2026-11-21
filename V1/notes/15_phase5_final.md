# Phase 5 — freeze & paper-ready

Date opened: 2026-11-21. **No new methods.**

## 0. Budget check (before gap fills)

| Run | Seeds complete | Episodes/decisions | Wall-clock / seed | Status |
|-----|----------------|--------------------|-------------------|--------|
| Phase 1 `phase1_onestep_dqn` (=L0 recipe) | **5**/5 | 150×100 = 15 000 | ~0.3 min | OK |
| 4e L0–L4 | **5**/5 each | 15 000 decisions | ~0.3–0.5 min | OK |
| 4e L5–L6 | **5**/5 each | 60 000 | ~1.0–1.3 min | OK |
| 3d probs-only / 3e unc+refer | **5**/5 | 60 000 | ~2.2–3.1 min | OK |
| 4b c=0, c=2 | **5**/5 | 150 000 ep | ~11–16 min | OK |
| 4b c∈{0.05,0.1,0.25} | **3**/3 (by design) | 150 000 | ~14–16 min | OK (screen) |
| 4d fused all c | **3**/3 (by design) | 150 000 | ~10–15 min | OK screen; **headline c=0.05 → extend to 5** |
| 4f A/B/C all c | **3**/3 (by design) | 150 000 (+ λ probes) | ~13–41 min | OK screen; **headline C c=0.05 → extend to 5** |
| Phase 6 A/C/A+C/E | **3**/3 (screen) | 60 000 (L0-E: 15 000) | ~1–1.6 min | OK |
| Phase 6 B | eval-only | — | — | OK |

**Nothing ended early** (no truncated episode counts).  
**Intentional short seed counts:** mid-cost 4b/4d/4f and Phase 6 screens used 3 seeds as pre-registered.  
**Gap fills required for paper headlines:** `phase4d_fused_ddqn_c0p05` seeds 3–4; `phase4f_c_c0p05` seeds 3–4 (λ stays frozen at 0.1 from HAM val). L0/L5 already 5 seeds — no retrain.

## Gap-fill log

*Filled as runs complete.*

## Deliverables

- `results/final/numbers.json`
- `results/final/tables/T1–T4` (CSV + TeX)
- `results/figures/F1–F6` via `scripts/make_figures.py`
- README / licences / `notes/15` summary
