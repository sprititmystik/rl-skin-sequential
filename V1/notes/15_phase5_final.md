# Phase 5 — freeze & paper-ready

Date: 2026-11-21. **No new methods.**

## 0. Budget check

| Run | Seeds complete | Episodes/decisions | Wall-clock / seed | Status |
|-----|----------------|--------------------|-------------------|--------|
| Phase 1 `phase1_onestep_dqn` (=L0 recipe) | **5**/5 | 150×100 = 15 000 | ~0.3 min | OK |
| 4e L0–L4 | **5**/5 each | 15 000 decisions | ~0.3–0.5 min | OK |
| 4e L5–L6 | **5**/5 each | 60 000 | ~1.0–1.3 min | OK |
| 3d / 3e | **5**/5 | 60 000 | ~2.2–3.1 min | OK |
| 4b c=0, c=2 | **5**/5 | 150 000 ep | ~11–16 min | OK |
| 4b c∈{0.05,0.1,0.25} | **3**/3 (by design) | 150 000 | ~14–16 min | OK screen |
| 4d fused mid-c | **3**/3 (by design) | 150 000 | ~10–15 min | OK screen |
| 4d fused **c=0.05** | **5**/5 after gap fill | 150 000 | ~12–16 min | OK headline |
| 4f A/B/C screens | **3**/3 | 150 000 | ~13–41 min | OK screen |
| 4f-C **c=0.05** | **5**/5 after gap fill | 150 000 | ~20–41 min | OK headline |
| Phase 6 A/C/A+C/E | **3**/3 | 60 000 (L0-E: 15 000) | ~1–1.6 min | OK |
| Phase 6 B | eval-only (5-seed ckpts) | — | — | OK |

**Nothing ended early.** Intentional 3-seed screens at mid costs / Phase 6. Gap fills: seeds 3–4 for `phase4d_fused_ddqn_c0p05` and `phase4f_c_c0p05` (λ frozen 0.1). L0/L5 already 5 seeds — no retrain.

## Gap-fill log

- Trained 4d fused c=0.05 seeds 3–4; re-eval ISIC → net R **0.465±0.022** (n=5).
- Trained 4f-C c=0.05 seeds 3–4 (λ=0.1); re-eval ISIC → net R **0.524±0.015** (n=5); still &lt; gated **0.545**.
- Re-ran Phase 6 Idea B with 5-seed 4f-C ensemble → majority net R **0.545** (PASS vs pre-reg).

## Deliverables (done)

| Item | Path |
|------|------|
| Numbers | `results/final/numbers.json` |
| Tables | `results/final/tables/T1–T4` (`.csv` + `.tex`) |
| Figures | `results/figures/F1–F6` (`.pdf` + `.png`) via `scripts/make_figures.py` |
| Request bins (F4) | `results/raw/phase5_request_bins.json` |
| Repro | README, `LICENSE`, `NOTICE`, `requirements.txt`, `.gitignore` |

### Final T2 (ISIC mean R / mism, n=5 unless noted)

| Rung | mean R | mism |
|------|--------|------|
| L0 | 0.703±0.023 | 0.123±0.025 |
| L5 | 0.659±0.018 | 0.089±0.013 |
| L6 (post-hoc) | 0.594±0.058 | 0.097±0.019 |
| L5 ens. majority | 0.670 | 0.088 |
| E[R] prior-corr | 0.749 | (high mism) |

### Final T3 (c=0.05, ISIC net R; gated = 4f-C rate-matched)

| Method | net R | mism |
|--------|-------|------|
| Never | 0.505 | 0.221 |
| Gated | 0.545 | — |
| Raw DDQN (4b, n=3) | 0.455±0.008 | 0.256±0.006 |
| Fused DDQN (4d, n=5) | 0.465±0.022 | 0.230±0.009 |
| 4f-C (n=5) | 0.524±0.015 | 0.239±0.006 |
| 4f-C ensemble | 0.545 | 0.238 |

Regenerate: `python -u scripts/build_final_numbers.py && python -u scripts/make_figures.py`.

## Follow-up (2026-11-26)

- Rebuilt `numbers.json` / figures after fixed 5-seed Idea B ensemble (numbers timestamp after ensemble).
- T3 paired bootstrap (`scripts/compute_t3_paired.py` → `results/raw/phase5_t3_paired.json`):
  - (a) 4f-C ens − gated: ΔnetR −0.0004 [−0.027, +0.026] p=1; Δmism +0.002 [−0.010, +0.014] p=0.78
  - (b) gated − never mism: Δ +0.015 [−0.002, +0.034] p=0.10
  - (c) 4f-C − fused (n=5): ΔnetR +0.059 [+0.031, +0.086] p=0; Δmism +0.009 [+0.001, +0.017] p=0.023
- Footnotes on T2/T3 (Barata released vs OOF ResNet; not comparable). Raw DDQN marked n=3.
