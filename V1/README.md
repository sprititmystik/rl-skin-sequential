# Sequential RL for skin-lesion diagnosis (BIOE70077)

Coursework reproduction and extension of Barata et al., *Nat Med* 2023: one-step DQN on CNN beliefs, then sequential DDQN that may request metadata / uncertainty before diagnosing, compared with expected-reward (E[R]) and rate-matched gated baselines under domain shift (HAM → ISIC 2018 Task 3).

**Upstream.** [Skin_RL](https://github.com/catarina-barata/Skin_RL) (Apache-2.0); CNN [dermatoscopy_resnet34_nmed_2020](https://github.com/ptschandl/dermatoscopy_resnet34_nmed_2020) (MIT). Commits: `third_party/SOURCES.md`. Our code inherits Apache-2.0 notice for Skin_RL-derived pieces (`LICENSE`, `NOTICE`).

## Status

Phases 0–4f and Phase 6 exploration are frozen. **Phase 5** packages paper numbers/tables/figures (no new methods).

| Artefact | Path |
|----------|------|
| Single source of truth | `results/final/numbers.json` |
| Tables T1–T4 | `results/final/tables/` (CSV + LaTeX) |
| Figures F1–F6 | `results/figures/` (PDF + PNG) |

## Environment

```bash
cd V1
mamba env create -f environment.yml   # or: pip install -r requirements.txt
conda activate rl-skin
export KMP_DUPLICATE_LIB_OK=TRUE      # macOS OpenMP double-init
```

Pinned: Python 3.11, `torch==2.14.1`, `torchvision==0.29.1`, `gymnasium==1.4.0` (see `environment.yml` / `requirements.txt`). Hardware used: Apple M-series (MPS).

## Data (not in git; CC BY-NC 4.0)

| Dataset | What | Where |
|---------|------|--------|
| HAM10000 | 10 015 training images + metadata | Harvard Dataverse (Tschandl / ISIC) |
| ISIC 2018 Task 3 | Test images + ground truth | ISIC Archive / Dataverse |

Place under `data/` (gitignored):

```
data/raw/HAM10000_images/
data/raw/ISIC2018_Task3_Test_Images/   # drop ISIC_0035068 → 1511 lesions
data/raw/*.csv / *.tab                 # age, sex, site + labels
data/skin_rl/                          # optional Skin_RL precomputed arrays
```

Licence: **CC BY-NC 4.0** (non-commercial). Do not commit images or large checkpoints.

Feature caches used by eval/figures live under `features/` (also gitignored). Training dumps `*.pt` under `results/raw/` (gitignored via `*.pt`).

## Regenerate paper tables & figures (no raw images)

From `V1/`, with `results/raw/**/summary.json` present:

```bash
python -u scripts/build_final_numbers.py   # → results/final/numbers.json + tables/
python -u scripts/make_figures.py          # → results/figures/F1–F6.{pdf,png}
# optional F4 panels b/c (needs features + one 4f-C checkpoint):
python -u scripts/compute_request_bins.py
```

Expected wall-clock on M-series: numbers + figures **&lt; 1 min**; request bins **~5 s** if features cached.

## Headline seeds & budgets

| Run | Seeds | Decisions / seed | ~wall-clock / seed |
|-----|-------|------------------|--------------------|
| Phase 1 / 4e L0–L4 | 5 | 15 000 | 0.3–0.5 min |
| 4e L5–L6 | 5 | 60 000 | ~1–1.3 min |
| 4b / 4d / 4f sequential | 3 (screen) or **5** (headline c=0.05) | 150 000 ep | ~10–40 min |
| Phase 6 A/C/A+C/E | 3 | 60 000 (L0-E: 15 000) | ~1–1.6 min |

Seeds: `{0,1,2,3,4}` for 5-seed headlines (L0, L5, 4d fused c=0.05, 4f-C c=0.05). Mid-cost screens intentionally used 3 seeds.

## Folder map

```
V1/
  configs/           # frozen YAML run configs (no personal paths)
  src/               # envs, agents, rewards, evaluation
  scripts/           # train_*, eval_*, build_final_numbers, make_figures
  results/raw/       # per-run summary.json (+ ignored *.pt)
  results/final/     # numbers.json, tables/
  results/figures/   # F1–F6
  notes/             # phase logs; AI use → notes/ai_use_log.md only
  third_party/       # SOURCES.md (+ local clones gitignored)
  data/, features/   # gitignored
```

## Licence / AI

- Code: Apache-2.0 notice for Skin_RL-derived code (`LICENSE`, `NOTICE`).
- Data: CC BY-NC 4.0 (not redistributed here).
- Generative AI use (course disclosure): `notes/ai_use_log.md` only.
