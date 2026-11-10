# Sequential RL for skin-lesion diagnosis (BIOE70077)

**Coursework task.** Does RL add value when skin-lesion diagnosis is *sequential* (request metadata / uncertainty / refer before committing), compared with Barata et al. 2023 one-step DQN and a strong expected-cost / threshold baseline, at matched average information cost?

**Source.** Barata et al., *Nat Med* 2023. Code: [Skin_RL](https://github.com/catarina-barata/Skin_RL) (Apache-2.0). CNN: [dermatoscopy_resnet34_nmed_2020](https://github.com/ptschandl/dermatoscopy_resnet34_nmed_2020) (MIT). Exact commits: `third_party/SOURCES.md`.

**Own vs inherited.** Untouched upstream clones live in `third_party/`. All new environments, agents, baselines, and evaluation code will live in `src/` (Phase 1+).

## Status

- [x] Phase 0 — setup, data inventory, Skin_RL install test  
- [x] Phase 1 — reproduce Barata one-step DQN  
- [x] Phase 2 — threshold / expected-cost baseline  
- [x] Phase 3a — OOF ResNet-34 + uncertainty gates  
- [x] Phase 3 — OOF matched baselines + unc/refer DQN (correct TD; see `notes/07`)  
- [x] Phase 3c — prior+temperature calibration; Huber DQNs on `oof_cal` (**v2**; weak gate pass; see `notes/07`)  
- [x] Phase 3d — MSE + prior-only; one-sided gate **PASS** (absolute \|ΔR\| was a spec error; see `notes/07`)  
- [x] Phase 3e — per-fold ISIC states (primary); unc+refer MSE DQNs; gap vs E[R] shrinks 0.073→0.019 (see `notes/07`)  
- [x] Phase 4a — ISIC metadata OK; VOI CV +0.066 R; gated ISIC baselines (see `notes/08`, `notes/09`)  
- [x] Phase 4b — sequential DDQN all costs; c=0 PASS (reward-only); ISIC eval vs matched gated (see `notes/09`)  
- [x] Phase 4d — HAM h2h (DDQN≥gated in-domain); fused-state DDQN; ISIC fused≈raw≪gated (see `notes/10`)  
- [x] Phase 4e — Barata DQN ladder L0→L5 on Phase 1 setting (see `notes/11`)  
- [x] Phase 4f — shift-robust A/B/C; ISIC↑ vs 4d but **FAIL** vs gated (see `notes/12`)  
- [ ] Phase 4c — PPO (fused state)  
- [ ] Phase 5 — evaluation, ablations, figures  

See `notes/01_phase0_report.md` for the Phase 0 report.

## Setup (local conda, not system-wide)

```bash
# from V1/
mamba env create -f environment.yml
conda activate rl-skin
export KMP_DUPLICATE_LIB_OK=TRUE   # avoids OpenMP double-init crash on this Mac
```

Hardware used for Phase 0: Apple M5 Pro, 24 GB RAM, arm64, macOS. PyTorch MPS works.

## Data (not in git)

| Path | Contents |
|------|----------|
| `data/skin_rl/` | Precomputed Skin_RL features + probs for HAM10000 (and patient-level arrays) |
| `data/raw/HAM10000_images/` | 10,015 training jpgs |
| `data/raw/ISIC2018_Task3_Test_Images/` | 1,512 test jpgs (drop `ISIC_0035068` for the paper’s 1,511) |
| `data/raw/*.tab` / `*.csv` | HAM metadata + ISIC test ground truth (includes age, sex, site) |

Original zip archives may still sit under `data/raw/` after unpacking; safe to delete once the image folders look right. Nothing under `data/` is committed.

## Reproduce later

Commands for baseline / contribution runs will be listed here once Phase 1 configs exist (`configs/`, `scripts/`).

## Licence / AI

Reused code: Apache-2.0 (Skin_RL), MIT (ResNet-34). Generative AI use: `notes/ai_use_log.md`.
