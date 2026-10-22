# Phase 0 report — Setup & install test

Date: 2026-10-22. Hardware: **Apple M5 Pro**, 24 GB, arm64, macOS. Conda env: **`rl-skin`** (Python 3.11, Miniforge).

---

## 1. Skin_RL SharePoint data (moved into project)

**Source.** `~/Downloads/Skin_RL_Data/` (unzipped). Zip left untouched at `~/Downloads/Skin_RL_Data.zip`.  
**Destination.** `V1/data/skin_rl/`  
**Git.** `data/` is in root `.gitignore` — confirmed via `git check-ignore`.

### Files

| File | Size | Role |
|------|------|------|
| `nmed_rn34_ham10k_vectors.npy` | 19.6 MB | CNN **features** (ResNet-34 GAP), HAM10000 |
| `vectorDB.csv` | 0.76 MB | CNN **softmax probs** (7 classes) + `dx` |
| `patient_embeddings.npy` | 107.9 MB | Patient-centred scenario states |
| `gt_patients_embeddings.npy` | 0.21 MB | Patient-centred labels / melanoma flags |
| `HAM10000_Test_Set/` | empty | **No test features shipped** |

### Array / table inspection

| Asset | Shape / rows | dtype / columns |
|-------|--------------|-----------------|
| `nmed_rn34_ham10k_vectors.npy` | `(10015, 512)` | `float32` |
| `vectorDB.csv` | 10015 rows | `akiec, bcc, bkl, df, mel, nv, vasc, dx` |
| `patient_embeddings.npy` | `(524, 52, 519)` | `float64` = 512 feats + 7 probs; pad to 52 slots |
| `gt_patients_embeddings.npy` | `(524, 52)` | `float64` in `{0,1}`; **55** ones on valid lesions (= melanomas in paper) |

`vectorDB` class probabilities sum to ~1.0 per row. Label `scc` (197) + `akiec` (130) = 327 — Skin_RL demo maps `scc → akiec` to match HAM’s 7-class scheme.

**First 3 CSV rows:** mostly `nv` with high `nv` probability (full head printed during inspection; see session logs).

### Train vs test

| Asset | Split |
|-------|-------|
| `nmed_*.npy` + `vectorDB.csv` | **HAM10000 train set** (10,015 images) — used by Skin_RL demos; paper’s RL also trains here (80/20 image split inside) |
| `patient_*.npy` | **Separate** patient-monitoring cohort (524 patients, ~7,376 lesions) — Phase 1 diagnosis baseline does not need this |
| External ISIC 2018 test features | **Missing** (`HAM10000_Test_Set/` empty) — must extract with ResNet-34 after downloading test images |

### Joining to metadata / ISIC test

**`vectorDB.csv` has no `image_id`.** Alignment:

1. Sort `HAM10000_metadata` by `image_id`.  
2. Map `vdb.dx`: `scc → akiec`.  
3. Row-wise `dx` then matches metadata **100%** (10,015/10,015).  

So join key is **row index after sorting metadata by `image_id`**, recovering `lesion_id`, `age`, `sex`, `localization`.

**ISIC 2018 Task 3 test metadata: available.** Downloaded small tab only:

`ISIC2018_Task3_Test_GroundTruth.tab` (Dataverse) has columns  
`lesion_id, image_id, dx, dx_type, age, sex, localization, dataset` — **1,512** rows (drop `ISIC_0035068` → **1,511** as in the paper).  
Age missing on 282/1512 images; sex/localization missing on 1 each. Sequential eval on the official test set is therefore possible with missing-age handling (impute / mask / drop — decide in Phase 4 design).

---

## 2. Folder structure & third_party

Created under `V1/`: `README.md`, `environment.yml`, `third_party/`, `data/`, `features/`, `src/{envs,agents,baselines,evaluation}/`, `configs/`, `scripts/`, `results/raw/`, `figures/`, `notes/`.

| Repo | Commit |
|------|--------|
| Skin_RL | `442dbb23941b9196d60250b32bf4c0ed910808ac` |
| dermatoscopy_resnet34_nmed_2020 | `333cc289d9ee713c842080b05f53eb58efbb0129` |

Recorded in `third_party/SOURCES.md`. ResNet weights `*.ptw` gitignored (~85 MB stays local after clone).

---

## 3. Conda / install test (Apple Silicon)

| Check | Result |
|-------|--------|
| `mamba env create -f environment.yml` | **OK** — env `rl-skin`, Python 3.11 |
| PyTorch MPS | **OK** — `torch 2.14.1`, `mps_available=True`, forward pass on MPS succeeded |
| Skin_RL pinned stack (TF 2.8, numpy 1.20, gym 0.23) | **TF 2.8 has no arm64 wheel** on current PyPI |
| Closest TF (`tensorflow-macos` / TF 2.16→2.21) | Installs, but **demo does not run unmodified** |
| Demo failure modes | (1) Keras 3 rejects `Input(519)` (needs `shape=(519,)`); (2) `labels[labels=='scc']='akiec'` fails on read-only array from pandas |

**Decision (faithful port).** Keep `third_party/Skin_RL` untouched as reference. Implement Phase 1 DQN in **PyTorch** under `src/` with the same: Q-net (Dense 256 + concat probs), Huber loss, Adam lr 0.025, replay 10k, ε=0.2, target net, reward table, feature∥prob state. Document every intentional difference (framework, update schedule if demo ≠ paper Methods).

Optional later: a tiny shim that only adapts I/O without claiming “ran upstream TF 2.8”.

OpenMP note: set `KMP_DUPLICATE_LIB_OK=TRUE` on this machine to avoid libomp double-init abort when importing torch + other libs.

---

## 4. Datasets you must download manually

Do **not** commit these. Suggested layout under `V1/data/raw/`:

| # | What | Where from | Put at | Size (approx) | Needed for |
|---|------|------------|--------|---------------|------------|
| 1 | HAM10000 images part 1+2 | [Dataverse DBW86T](https://doi.org/10.7910/DVN/DBW86T) | `data/raw/HAM10000_images/` | ~2.7 GB | Recompute / verify CNN features; optional if we trust Skin_RL npy |
| 2 | ISIC 2018 Task 3 **test images** | Same Dataverse `ISIC2018_Task3_Test_Images.zip` or [ISIC challenge](https://challenge.isic-archive.com/data/#2018) | `data/raw/ISIC2018_Task3_Test_Images/` | ~400 MB | Phase 1 external test (extract 512-d features + softmax with ResNet-34) |
| — | HAM metadata + ISIC test GT | **Already downloaded** (small `.tab`s) | `data/raw/*.tab` | <2 MB | Joins / labels / age-sex-site |

**Already present (no action):** Skin_RL precomputed HAM features+probs in `data/skin_rl/`.

**Patient-centred Dataverse** (doi:10.7910/DVN/PWQMQ7) — only if we reproduce the multi-lesion monitoring scenario (not required for diagnosis/sequential lesion episodes).

---

## 5. ISIC test metadata — verdict

**Per-image age / sex / localization exist** in the public Harvard Dataverse ground-truth tab for the ISIC 2018 Task 3 test set.  
Fallback lesion-level HAM holdout is **not** required for metadata, but remains useful for lesion-grouped validation during training. Handle **missing age** (282 images) explicitly in the sequential env.

---

## 6. Phase 0 complete — ready for Phase 1 after your review

**Next (Phase 1), when you approve:**

1. Build feature cache for ISIC test (needs your download of test images) **or** start one-step DQN training/eval on HAM holdout first while images download.  
2. PyTorch port of Skin_RL diagnosis DQN + 5 seeds.  
3. Report acc / balanced acc / MEL & BCC sens vs CNN alone vs paper numbers.

**Please confirm:**  
- Data inventory & join story above look correct.  
- Approve downloading ISIC test images (~400 MB) into `data/raw/` (you download, or I fetch with your OK).  
- Approve starting the PyTorch DQN port in `src/` (no edits to `third_party/`).
