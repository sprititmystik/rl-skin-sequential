# Generative AI use log

For paper Acknowledgements and README. Update after each substantial session.

| Date | Tool | What it helped with | What I did myself |
|------|------|---------------------|-------------------|
| 2026-10-22 | Cursor (Composer agent) | Extracted and summarised BIOE70077 brief + Barata et al. 2023 into `notes/00_brief_and_paper_summary.md`; checked Skin_RL README/requirements and Data_Download redirect (no large downloads). | Read/approved summary; will own all experimental design choices and every logged result. |
| 2026-10-22 | Cursor (Composer agent) | Phase 0: moved Skin_RL SharePoint data into `data/skin_rl/`; inspected npy/csv; cloned third_party at recorded commits; created `rl-skin` conda env; tested MPS; attempted Skin_RL TF demo (failed on Keras 3 / read-only labels); downloaded small Dataverse metadata tabs; wrote `01_phase0_report.md`. | Confirmed move; will download large image zips; will approve Phase 1 PyTorch port before coding agents. |
| 2026-10-22 | Cursor (Composer agent) | Phase 1: PyTorch DQN port, ISIC feature extract, 5-seed training, metrics vs paper; fixed eval-mode dropout bug and re-ran. | Reviewed numbers; owns interpretation vs Barata; approved continuing to Phase 2. |

## 2026-11-21 — Phase 6 shortlist
- Tool: Cursor agent (Composer).
- Purpose: draft `notes/14_exploration_log.md` shortlist and pre-registered success criteria from notes/00–12; no training runs.

## 2026-11-21 — Phase 6 exploration runs
- Tool: Cursor agent (Composer).
- Purpose: implement/run Ideas B, A, C, A+C, E; log in notes/14; no invented numbers.

## 2026-11-21 — Phase 5 freeze / paper-ready
- Tool: Cursor agent (Composer).
- Purpose: budget check; 5-seed gap fills (4d/4f-C c=0.05); `numbers.json` + T1–T4; `make_figures.py` F1–F6; README/LICENCE/NOTICE; no new methods.
- Human: owns all quoted numbers and interpretation; regenerates from `results/raw` summaries.

## 2026-11-26 — Phase 5 follow-up
- Tool: Cursor agent (Composer).
- Purpose: rebuild numbers/figures; T3 paired bootstrap tests; T2/T3 CNN footnotes; raw DDQN n=3; no training.
