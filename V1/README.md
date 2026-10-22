# Sequential RL for skin-lesion diagnosis (BIOE70077)

**Coursework task.** Does RL add value when skin-lesion diagnosis is *sequential* (request metadata / uncertainty / refer before committing), compared with Barata et al. 2023 one-step DQN and a strong expected-cost / threshold baseline, at matched average information cost?

**Source.** Barata et al., *Nat Med* 2023. Code: [Skin_RL](https://github.com/catarina-barata/Skin_RL) (Apache-2.0). CNN: [dermatoscopy_resnet34_nmed_2020](https://github.com/ptschandl/dermatoscopy_resnet34_nmed_2020) (MIT). Exact commits: `third_party/SOURCES.md`.

**Own vs inherited.** Untouched upstream clones live in `third_party/`. All new environments, agents, baselines, and evaluation code will live in `src/` (Phase 1+).

## Status

- [x] Phase 0 — setup, data inventory, Skin_RL install test  
- [ ] Phase 1 — reproduce Barata one-step DQN  
- [ ] Phase 2 — threshold / expected-cost baseline  
- [ ] Phase 3 — one-step + uncertainty + refer  
- [ ] Phase 4 — sequential agent  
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
| `data/skin_rl/` | Precomputed Skin_RL SharePoint pack (features + probs for HAM10000; patient-level arrays) |
| `data/raw/` | Small Harvard Dataverse tabs (HAM metadata + ISIC 2018 test GT with age/sex/site) |

**Still needed (manual download — do not commit):**

1. HAM10000 images (Dataverse doi:10.7910/DVN/DBW86T) → `data/raw/HAM10000_images/` if we recompute CNN features  
2. ISIC 2018 Task 3 test images → `data/raw/ISIC2018_Task3_Test_Images/` for external test feature extraction (`HAM10000_Test_Set/` in the Skin_RL pack was **empty**)

## Reproduce later

Commands for baseline / contribution runs will be listed here once Phase 1 configs exist (`configs/`, `scripts/`).

## Licence / AI

Reused code: Apache-2.0 (Skin_RL), MIT (ResNet-34). Generative AI use: `notes/ai_use_log.md`.
