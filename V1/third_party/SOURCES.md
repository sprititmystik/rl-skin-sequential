# Third-party sources (exact commits)

Do not edit code under this folder. All project logic lives in `../src/`.

| Repository | Licence | Commit (full) | Short | Cloned |
|------------|---------|---------------|-------|--------|
| [catarina-barata/Skin_RL](https://github.com/catarina-barata/Skin_RL) | Apache-2.0 | `442dbb23941b9196d60250b32bf4c0ed910808ac` | `442dbb2` | 2026-10-22 |
| [ptschandl/dermatoscopy_resnet34_nmed_2020](https://github.com/ptschandl/dermatoscopy_resnet34_nmed_2020) | MIT | `333cc289d9ee713c842080b05f53eb58efbb0129` | `333cc28` | 2026-10-22 |

## Notes

- Skin_RL paper: Barata et al., Nat Med 2023, doi:10.1038/s41591-023-02475-5
- ResNet-34 weights file in-repo: `model_last_epoch_34_torchvision0_3_state.ptw` (~85 MB). Gitignored via `*.ptw` in the project root `.gitignore`; obtain by cloning this commit or from the GitHub release of that repo.
- Skin_RL demo data is **not** in the git repo; see `../notes/01_phase0_report.md` and `../data/skin_rl/`.
