# Brief + source-paper summary (read before coding)

Read from: `brief.pdf` (BIOE70077, v1.0) and `barata2023.pdf` (Nature Medicine 2023).  
No code or installs yet. Phase 0 starts only after you approve this note.

---

## A. Coursework brief (BIOE70077) — what markers will mark

**Admin.** Individual coursework, 75% of module. Submit by **Mon 11 Jan 2027** (Canvas time):  
(1) paper PDF `FirstName_LastName.pdf` (6–12 pages, two-column IEEE-like),  
(2) `FirstName_LastName_supplementary.zip`. Paper must link a **public** repo (commit/tag matching the zip). Keep the paper itself out of the public repo until marked.

**Language of the brief.** *Must* = mandatory; *should* = strong recommendation with reason if you depart; *may* = optional.

### Section 4 — mandatory requirements (fail a criterion if missing)

- Correctly cited source paper + repo, with **version/commit recorded**
- Stated **coursework task / hypothesis**
- Working **baseline**
- **Reproduction** (or justified scaled reproduction) of a published result
- Well-delimited **contribution** distinct from the original
- **Controlled comparison** baseline vs contribution
- Quantitative evidence (+ qualitative if relevant)
- Critical discussion of what evidence does / does not show
- Complete paper within page limit
- Supplementary folder + online repository

“Download repo, run default demo, describe output” does **not** pass. Small + rigorous beats large + vague. Scale down rather than abandon controls.

### Section 7 — research plan (process they expect)

1. Topic → **coursework task** → **falsifiable hypothesis**  
2. Literature comparison table (not disconnected summaries)  
3. Full method write-up (MDP/POMDP/bandit; \(s_t,a_t,r_t,G_t\); architecture; loss; exploration; assumptions)  
4. Reproduce baseline; **explain** numerical mismatches  
5. Design contribution + controlled experiment (matched budgets, recorded seeds)  
6. Log every run: config file, run ID, seed, raw logs, software/hardware/time  
7. Analyse with alternative explanations; figures from scripts + uncertainty

### Section 8 — scaled reproduction

Allowed: fewer steps, smaller net, subset of tasks, etc. Must: preserve the comparison needed by the task; state what was reduced; show meaningful learning above random; apply **same** reduced budget to baseline and contribution; report hardware/time; never call a partial run an “exact” reproduction.

### Section 9 — paper structure (15 elements, this order)

Title → author+CID+repo link → abstract (150–250w) → keywords → intro (numbered contributions) → related work → methodology (inherited vs yours) → experimental design → results → discussion → limitations → conclusion → code/data availability → acknowledgements (incl. AI) → references.  
Abstract + conclusion are heavily weighted: they must state problem, task, method, contribution, setting, headline number, conclusion.

### Section 10 — supplementary + README

Folder: `README.md`, `src/`, `configs/`, `scripts/`, `results/raw/`, `figures/`, `environment.yml`, licence notes.  
**No** large public datasets/checkpoints in the zip — link them.  
README must cover: task; source paper/repo+commit; your contribution vs inherited; install + exact versions; data setup; commands for baseline + contribution; runtime/hardware; how to regenerate every figure/table; limitations; AI acknowledgement; citations/licences.  
Missing README steps = treated as not reproducible.

### Section 12 — rubric (5 × 20 = 100; pass 50%)

1. Task & contribution  
2. Method & literature  
3. Baseline & experimental design  
4. Results, analysis & discussion  
5. Writing & reproducibility  

Missing a Section 4 *must* → that criterion drops to the lowest band (0–9). Distinction (≥70) needs workshop/conference-reviewer standard.

### Section 14 — integrity + AI

- Only **open-access** data; every number from a **run you performed**, traceable to `results/raw/`  
- Collaboration OK if acknowledged; shared text/figures/results/substantial code = collusion  
- Generative AI **encouraged**; acknowledge tool, version, publisher, URL, purpose in paper + README  
- Disclose agents/MCP plugins (name, builder, source, what they did)  
- AI must **never** invent results or references; you own everything submitted  

---

## B. Barata et al. 2023 — method (Methods + core claims)

**Paper.** Barata, Rotemberg, et al. *A reinforcement learning model for AI-based decision support in skin cancer.* Nat Med 29:1941–1946 (2023). doi:10.1038/s41591-023-02475-5  
**Code.** Skin_RL (Apache-2.0): https://github.com/catarina-barata/Skin_RL  
**CNN.** ResNet-34 dermatoscopy (MIT): https://github.com/ptschandl/dermatoscopy_resnet34_nmed_2020  

### Clinical setup

7 ISIC classes: MEL, BCC, AKIEC, BKL, NV, DF, VASC.  
**SL:** fine-tuned ResNet-34 on HAM10000 (10,015 images), class-frequency-weighted CE → multiclass probabilities.  
**External test:** ISIC 2018 Task 3 test set, **n = 1,511** (one “easter egg” image dropped from 1,512).  
Reported SL on that test: **acc 77.8%**, MEL sens **61.4%** (CI 54.1–68.7), BCC sens **79.6%** (CI 71.4–87.8).

### RL formulation (diagnosis setting — our Phase 1 baseline)

- Framed as an MDP for “diagnostic decision support”, but **per lesion the agent chooses one diagnosis and receives an immediate reward** from an expert table. Episodes chain many lesions; \(\gamma = 0.99\) discounts rewards across subsequent lesions. Functionally close to a **contextual bandit** / one-step cost-sensitive classifier with DQN machinery (our project motivation).
- **State:** 1D vector = CNN **feature vector** (after GAP) **concatenated** with **class probabilities** (paper says “logits”; public demo uses softmax columns in a CSV).
- **Actions (diagnosis demo):** 7 class labels (optional 8th “unknown” in code, off by default).
- **Reward:** expert table (Fig. 1a). Correct MEL = +5, BCC = +3, AKIEC = +2, benign correct = +1; heavy penalties for missing MEL (e.g. predicting NV when MEL = −5). Table authored by three experts (H.K., P.T., V.R.).
- **Algorithm:** Deep Q-learning (Mnih et al.): ε-greedy (\(\varepsilon=0.2\)), replay buffer **10,000**, **target network**, **Huber** loss, **Adam lr = 0.025**, dropout **0.05**.
- **Q-network:** MLP — Dense(256, ReLU) on CNN features → concat with class probs → Dense(|A|, linear).
- **Updates (paper):** Q every 4 iters, target every 8,000 (patient-level scenario differs). Demo script uses slightly different update schedules — document when porting.
- **Train split for RL:** HAM10000 **80/20** (paper); demo uses `train_test_split(..., random_state=111, stratify=labels)` — **image-level**, not lesion_id grouped (leakage risk we must fix for *our* splits).
- **Software (paper):** Python 3.8, TF 2.8, NumPy 1.20.3, sklearn 1.1.2, pandas 1.3.4, Gym 0.23.1.

### Key published diagnosis results (same 1,511 test images)

| Model | Acc | MEL sens | BCC sens |
|-------|-----|----------|----------|
| SL (CNN) | 77.8% | 61.4% | ~79.6% |
| RL (DQN) | 79.2% | **79.5%** (73.5–85.6) | **87.1%** (80.3–93.9) |

RL also **raises prediction entropy** (less overconfident when wrong). Reader study (89 derms): +12.0% correct diagnoses with RL vs no AI; optimal management 57.4% → 65.3%.

### Threshold / expected-cost baseline (paper’s own limitation — our Phase 2)

In binary and multiclass **management** scenarios, a **threshold-tuned SL** (expert probability cutoffs) matched or **beat** RL on some metrics (e.g. malignant mismanagement: naïve 21.8%, RL 13.4%, **threshold SL 5.2%**). Authors state RL is “not necessarily the best solution” and thresholds need no retraining. **This is the limitation our hypothesis attacks** by making the problem truly sequential.

### Datasets named in paper

| Data | Role | Access |
|------|------|--------|
| HAM10000 images + metadata | Train SL + RL | Harvard Dataverse doi:10.7910/DVN/DBW86T; also ISIC |
| ISIC 2018 Task 3 test images | External test (n=1511) | https://challenge.isic-archive.com/data/#2018 |
| ISIC 2018 Task 3 GT | Labels for test | Same Dataverse |
| Patient-centred 7,375 lesions / 524 pts | Multi-lesion monitoring scenario | Dataverse doi:10.7910/DVN/PWQMQ7 |
| Skin_RL demo pack | Precomputed CNN features + CSV for demos | tinyurl → SharePoint (`Data_Download.txt`) |

**Skin_RL data link check (no download yet):** `https://tinyurl.com/2p82eve9` resolves to a **ULisboa OneDrive/SharePoint** folder `Skin_RL_Data`. Unauthenticated HTTP returned **403**; may still open in a browser if the share is public, or may need the authors’ permission. Demo expects at least:

- `data/nmed_rn34_ham10k_vectors.npy` — ResNet-34 feature vectors  
- `data/vectorDB.csv` — per-image probs + `dx` (+ id columns)  

i.e. **pre-computed features**, not raw images, for the TF demos.

### Metadata for sequential actions (flag for Phase 0)

- **HAM10000:** `HAM10000_metadata.csv` has `lesion_id`, `dx`, `age`, `sex`, `localization` — enough for request-metadata actions **and** lesion-level splits.
- **ISIC 2018 test:** paper reports **aggregate** age/sex for the 1,511-image cohort; it is **not yet verified** whether public downloads include **per-image** age/sex/site for the test set.  
  **If missing:** propose evaluating sequential agents on a **lesion-level held-out split of HAM10000** (grouped by `lesion_id`), and use ISIC test only for one-step CNN/RL reproduction that does not need metadata — state this clearly in Experimental Design.

---

## C. Our project (mapped to the brief)

**Coursework task.** Does RL add value when skin-lesion diagnosis is a **sequential** decision (request metadata / uncertainty / refer before committing), vs one-step DQN and a strong expected-cost/threshold baseline, at **matched average information cost**?

**Hypothesis (falsifiable).** A DQN that can (a) request age/sex/site, (b) request a CNN uncertainty estimate, or (c) refer, each at small cost, will **reduce mismanaged malignant lesions** vs Barata one-step DQN **and** vs Bayes/threshold baseline, at matched mean info cost.

**Why this fits Section 5.** Changes state/action/reward for a documented limitation (thresholds ≈ RL in one-step); controlled comparison; not “just run the repo”.

**Hard process rules we will keep.** No invented numbers; `third_party/` vs `src/`; config-driven runs; lesion-level splits; 5 seeds (3 min); figures only from `scripts/`; AI log; Apple Silicon / conda / PyTorch MPS; ask before system-wide installs or large downloads.

---

## D. Immediate Phase 0 questions (for your go-ahead)

1. Confirm summary accuracy / anything to correct.  
2. OK to create conda env **locally** (Miniforge, Python 3.11) named something like `rl-skin` — not system-wide?  
3. OK to `git clone` Skin_RL + ResNet-34 repos into `V1/third_party/` (small code only)?  
4. You will manually download datasets when we list exact paths — I will not start large downloads until you say so.  
5. Preference if SharePoint Skin_RL_Data is inaccessible: recompute features from ResNet-34 ourselves after you download HAM10000?

---

*Next step after your review: Phase 0 (env + clone + install test + data instructions + ISIC metadata check). No coding of agents until Phase 0 report.*
