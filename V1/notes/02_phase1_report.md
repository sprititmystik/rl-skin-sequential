# Phase 1 report — Reproduce Barata one-step DQN

Date: 2026-10-22. Hardware: Apple M5 Pro, 24 GB, MPS. Env: `rl-skin`.

## What we ran

1. **CNN features (ISIC 2018 test).** `scripts/extract_features.py` + `configs/phase1_extract_isic_test.yaml`  
   ResNet-34 weights from `third_party/dermatoscopy_resnet34_nmed_2020` @ `333cc28`.  
   Feature scale matched Skin_RL HAM cache (`feature_divisor=10015`). ~27 s on MPS.

2. **One-step DQN.** PyTorch port of Skin_RL diagnosis agent  
   (`src/agents/dqn.py`, `src/envs/diagnosis_onestep.py`, `scripts/train_onestep_dqn.py`).  
   Config: `configs/phase1_onestep_dqn.yaml` — 5 seeds, 150 episodes × 100 patients, paper-like hparams (γ=0.99, ε=0.2→0.1, Adam 0.025, Huber, replay 10k, update every 4, target every 8000).  
   Train/val: **lesion-level** GroupShuffleSplit on HAM10000 (seed 111).  
   Eval: ISIC test n=1511 (dropped easter egg).  
   Checkpoint: best validation **mean reward**.

Raw logs: `results/raw/phase1_onestep_dqn/` (and a first buggy run kept as `phase1_onestep_dqn_buggy_evalmode/` where dropout stayed off after val — not used below).

Val→test collapse diagnostics (feature shift, probs-only ablation, extractor check, 4× budget): see `notes/03_phase1_diagnostics.md` and `results/raw/phase1_diagnostics/`.

## Results (logged numbers only)

### Supervised CNN on ISIC test (our extraction)

| Metric | Ours | Paper |
|--------|------|-------|
| Balanced accuracy | **0.778** | **0.778** (“average accuracy” in the paper) |
| Overall accuracy | 0.802 | — |
| MEL sensitivity | **0.614** | 0.614 |
| BCC sensitivity | **0.796** | 0.796 |

The paper’s “77.8% average accuracy” is **balanced accuracy** (mean per-class recall). Our CNN bacc on ISIC test is **0.778** exactly; MEL/BCC sensitivity also match to three decimals. Overall (micro) accuracy is higher (0.802).

CNN val→test: bacc 0.813 → 0.778 (small drop).

### One-step DQN (5 seeds, mean ± std)

| Metric | RL val | RL test | CNN test | Paper RL |
|--------|--------|---------|----------|----------|
| Balanced accuracy | 0.859 ± 0.012 | **0.647 ± 0.046** | 0.778 | **0.792** |
| Overall accuracy | 0.895 ± 0.003 | 0.721 ± 0.036 | 0.802 | — |
| MEL sensitivity | 0.803 ± 0.015 | **0.883 ± 0.044** | 0.614 | 0.795 |
| BCC sensitivity | 0.935 ± 0.012 | 0.714 ± 0.074 | 0.796 | 0.871 |
| Mean table reward | 1.070 ± 0.014 | 0.472 ± 0.121 | — | — |

Per-seed test MEL sens: 0.848, 0.924, 0.906, 0.912, 0.825.

**Collapse:** RL val bacc ≈ 0.86 vs test bacc ≈ 0.65, while CNN only moves 0.81 → 0.78. Fair paper comparison for RL is **bacc 0.647 vs paper 0.792**, not overall accuracy vs 0.792.

## What matches / what doesn’t

- **Matches qualitatively:** RL raises melanoma sensitivity a lot vs the CNN (0.61 → ~0.88), which is the main story in Barata diagnosis.
- **Does not match paper RL:** our test balanced accuracy (0.647) is well below theirs (0.792); BCC sensitivity is also lower; MEL sensitivity is higher. Not claiming an exact reproduction.
- **Open question before Phase 2:** whether the val→test collapse is feature distribution shift, the Skin_RL feature-scale quirk, or under-training — addressed in `notes/03_phase1_diagnostics.md`.

## Differences from inherited Skin_RL code

| Item | Skin_RL / paper | Ours |
|------|-----------------|------|
| Framework | TensorFlow 2.8 + Gym | PyTorch + custom env |
| Train/val split | image-level `train_test_split(..., 111)` | lesion-level GroupShuffleSplit |
| Q-net | Dense 256 + concat probs, dropout 0.05 | same |
| Loss / optim | Huber, Adam 0.025, clipnorm 1 | same |
| Updates | paper 4 / 8000; demo 10 / \|train\| | paper 4 / 8000 |
| Reward table | diagnosis table | same (class order akiec…vasc) |
| Done / TD target | when `done`, target forced to **−1** (`(r+γmaxQ')(1−d) − d`) | **same quirk** (inherited) |

## Phase 1 status

Baseline **works** and shows the expected MEL-sensitivity lift. Numbers are not a line-match to Nat Med; that gap is documented rather than smoothed over.

**Next:** finish diagnostics, then Phase 2 (expected-cost / threshold baseline) on the same reward table and eval set.
