# Status

Last updated: 2026-12-08

## Studies in this project

| Study | Spray split | Distance | Seasons | Code | Results | State |
| --- | --- | --- | --- | --- | --- | --- |
| First version | 3 buckets: left, center, right | 1D Wasserstein on raw EV and LA, combined as √(W_EV² + W_LA²) | 2015–2025 | `src/constant_hit/`, `scripts/` | `outputs/tables/`, `outputs/figures/` | Done; see open issues |
| Tensor experiment | EV × LA × spray tensor | Pearson r, cosine similarity | 2021–2024 | `experiments/tensor_profile.py` | `outputs/tables/ytoy_results.csv`, `outputs/figures/tensor/` | Done |
| Bhattacharyya experiment | 3 buckets | Bhattacharyya distance | 2021–2024 | none (script lost) | `outputs/tables/bhattacharyya_results.csv`, `outputs/figures/bhattacharyya/` | Results only |
| 2D Wasserstein (W2D) study | 5 zones of 18°, plus pull/center/oppo by handedness | 2D Wasserstein on EV × LA z-scored within each batter-season; permutation tests; BH-FDR | 2021–2025 | `src/spray_w2d/`, `scripts/w2d/`, `experiments/{arraez_demo.py,xrv}` | `data/processed/`, `outputs/w2d/figures/` | Done; article written |
| W2D stability experiment | 5 single zones, mirrored | Fixed-K 2D Wasserstein (league SD); correlation of W2D across non-overlapping season pairs vs a no-change permutation null | 2021–2025 (regular season) | `experiments/w2d_stability/w2d_stability.py` | `outputs/w2d_stability/` | Done (2026-12-08): zones at K = 30 and 50; zone groups at K = 100 and 50 |
| Zone-group experiment | 4 overlapping groups of adjacent zones (5&4, 4&3, 3&2, 2&1), mirrored so zone 1 is the pull line | 2D Wasserstein on EV × LA scaled by league SD, K = 100 subsamples; self-vs-others test and change test | 2021–2025 (regular season) | `experiments/zone_groups/zone_group_w2d.py` | `outputs/zone_groups/` | Done (2026-12-05); see [`docs/zone_group_experiment.md`](docs/zone_group_experiment.md) |

Article: `outputs/constant_hit.docx`, the write-up of the W2D study.

## History

- 2026-12-05: the W2D study, developed as a separate project, was merged into this repository. Its scripts were pointed at this project's folders; `POT` was added as a dependency.
- 2026-12-05: cleanup. Removed Python caches, four figures that were byte-identical to parameter-labelled copies, and a duplicate launcher (`run.command`, identical to `run.sh`). Removed `ipykernel` and the packages only it required.
- 2026-12-05: zone-group experiment run.
- 2026-12-08: prepared for public release. Comments and messages translated to English. The W2D package and folders were renamed to neutral names (`src/flare_burner` → `src/spray_w2d`, `scripts/flare_burner` → `scripts/w2d`, `outputs/flare_burner/figures` → `outputs/w2d/figures`). A side analysis of the year-to-year stability of the Savant flare/burner rate (two scripts, their input CSV, four figures) was moved to the local-only `archive/flare_burner/`; it is outside this project's research question. The zone-group write-up moved from this file to `docs/zone_group_experiment.md`.
- 2026-12-08: W2D stability experiment, a corrected version of `scripts/w2d/w2d_zone_corr.py` (fixed K, non-overlapping pairs, mirrored zones, no-change null). The observed correlation equals what batter-specific spread alone produces; the earlier r of 0.24–0.57 came mostly from sample size and the shared season. A first version of its null drew 2K balls directly from the pooled seasons; it was replaced, before the final runs, by label permutation that keeps each season's size, because the two differ when a season has about K balls (null r 0.20–0.31 versus 0.13–0.19).
- 2026-12-08: the W2D stability experiment was extended to the zone groups (`--unit group`, K = 100 and 50). The single-zone run at K = 30 was re-run after the change and reproduced the stored summary exactly. Same conclusion: no persistence of change size. Exploratory and not pre-planned: at K = 50 the edge groups G1 and G4 fall below the no-change null (lower-tail p = 0.005 and 0.025, no multiplicity correction), which does not appear at K = 100. The group run logs label the group column `zone`, but the CSVs name it `group`.

## Open issues

- `outputs/tables/wasserstein_results.csv` was produced with a minimum of 25 batted balls, but `scripts/run_analysis.py` now uses 50. Re-running it would replace the table and figures.
- The W2D scripts have not been re-run since the merge and the renames. The input files they reference exist, the paths resolve, and the tests pass, but their outputs have not been regenerated.
- `run_w2d_correlation.py`, `run_zone_w2d.py`, `pull_oppo_w2d.py`, `w2d_distribution_by_side.py`, and `w2d_zone_corr.py` in `scripts/w2d/` ask for minimum sample sizes while they run, so they cannot run unattended. `run_w2d_correlation.py` shows its figure without saving it, so the sample-size correlations quoted in the README come from the article.
- The studies read different Statcast copies: `data/raw/statcast_raw.csv` (first version), `data/raw/statcast_YYYY_raw.parquet` (W2D study), and a shared pitch-by-pitch Statcast folder outside this repository (zone-group experiment only). The W2D files include spring-training and postseason games (`fetch_statcast.py` downloads 1 March to 31 October); the zone-group experiment uses regular-season games only.
- `scripts/w2d/w2d_consistency_all.py` compares an observed W2D averaged over 10 subsamples with single-subsample permutation draws. The averaged statistic varies less than the null draws, so the test is conservative: only 0.33% of its 2,448 cells have p < 0.05, against 5% expected when every H0 is true (measured from `data/processed/w2d_consistency_all.csv`; that the averaging is the cause is an inference).
- The article describes the W2D study's normalization as a 0–1 scale and its unit as standard deviations; the code z-scores EV and LA within each batter-season (unit = 1 SD). The README follows the code. The article is unchanged.
- `data/external/pitches_with_xrv.parquet` (411 MB) comes from another project and is not tracked by Git, so `experiments/xrv/xrv_heatmap.py` cannot run from a fresh clone.
- `archive/` is ignored by Git and exists only on the author's computer.
- The first version does not adjust spray direction for batter handedness; the W2D study and the zone-group experiment do.
