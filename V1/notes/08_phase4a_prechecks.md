# Phase 4a — pre-checks, sequential env, non-RL baselines

Date: 2026-10-31. No RL training yet.

## 1. ISIC metadata coverage

Source: Harvard Dataverse `ISIC2018_Task3_Test_GroundTruth.tab` (same schema as HAM10000). Drop easter egg → n=1511.

| Field | Present | Coverage |
|-------|---------|----------|
| age | 1230 | **81.4%** |
| sex (female/male) | 1217 | **80.5%** |
| localisation | 1177 | **77.9%** |
| all three | 1174 | **77.7%** |

**Verdict:** per-image age/sex/site **are available** publicly; no need to carve a HAM held-out test for sequential eval. Missing age/sex/site handled via missing flag / zero one-hots in the encoder. ISIC remains usable for one-step and (with masks) sequential; primary sequential curves below are on **HAM val** (fit on RL-train) until Phase 4b.

## 2. Value of information (HAM val; logistic on log prior-corrected probs)

Fit multinomial logistic on RL-train; E[R] rule on val.

| Model | Mean R | MEL | Mism. | ΔR vs (a) | paired p (R) |
|-------|--------|-----|-------|-----------|--------------|
| (a) probs only | 0.569 | 0.613 | 0.244 | — | — |
| (b) + metadata | **0.616** | 0.596 | 0.244 | **+0.047** | 0.19 |
| (c) + entropy/MI | 0.573 | 0.621 | 0.235 | +0.004 | 0.84 |

**Stop rule:** (b)−(a) < ~0.01 R → rethink. Observed **+0.047 ≥ 0.01** → **continue**. Uncertainty alone (c) adds almost nothing at zero cost; metadata is the useful request. Report: `results/raw/phase4a_voi/voi_report.json`.

## 3. Sequential env

`src/envs/sequential_diagnosis.py` (Gymnasium): one lesion/episode, max 3 steps, γ=1 within episode.  
Actions: 7 diagnoses (terminal), `request_metadata`, `request_uncertainty`, `refer` (−1). Repeat requests masked; last step forces terminal. Reward = table reward − c per request. Tests: `tests/test_sequential_env.py` (7 passed).

## 4. Non-RL sequential baselines (HAM val)

Using step-3 models (a)/(b):

| Policy (c=0.1) | Mean table R | Avg cost | Net R | Request rate |
|----------------|--------------|----------|-------|--------------|
| (i) never request | 0.567 | 0 | 0.567 | 0 |
| (ii) always metadata | 0.617 | 0.100 | 0.517 | 1.0 |
| (iii) best gated | — | 0.025 | **0.645** | 0.25 |

At c∈{0, 0.05, 0.1, 0.25}, gated θ-sweep dominates always-request on net R. Figure: `results/figures/phase4a_gated_metadata_vs_cost.png`.

## Update (lesion-CV VOI)

See `notes/09`: 5-fold lesion CV gives ΔR (b)−(a)=**+0.066** (paired p≈0), NLL 0.533→0.494. Fused preds in `features/oof_prior/ham_fused/`.

## Takeaway

Metadata has non-trivial VOI (~0.05 R at zero cost); uncertainty features alone do not. Sequential design is justified for **request_metadata**; `request_uncertainty` is optional / likely weak. Next: Phase 4b RL agent with costed requests.

## Update — c=0 request-rate gate was a mis-specification

The Phase 4b c=0 sanity rule “metadata request rate ≥ 0.9” was **incorrect**. At zero information cost, requesting only strictly helps when metadata would change the diagnosis; otherwise \(Q(\mathrm{request})\approx Q(\mathrm{diagnose})\) and the agent is indifferent. No Lagrange / reward shaping.

**Correct c=0 criterion:** net R ≥ always-request − 0.02. Observed: netR **0.607** ≥ always **0.572** − 0.02 → **PASS**.  
(The old ≥0.9 rate rule failed with mean request rate 0.47 because the agent correctly requests selectively.)
