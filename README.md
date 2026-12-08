# Constant Hit

**Research question:** are there batters who show a similar pattern of batted-ball metrics (exit velocity and launch angle) in a specific spray-angle zone from one season to the next?

For each batter, spray-angle zone, and pair of consecutive seasons, the project compares the batter's exit-velocity (EV) and launch-angle (LA) distribution of balls in play in that zone with Wasserstein distances. "Similar" is tested in two senses:

1. **Self-consistency:** the batter's season N+1 distribution is no further from their own season N distribution than sampling noise allows (no detectable change).
2. **Consistent and distinctive:** the batter's season N+1 distribution is closer to their own season N than other batters' season N+1 distributions are.

## Key results

- **At the population level, yes.** In the zone-group experiment (2021–2025, four groups of two adjacent 18° zones), the median ratio of a batter's own year-to-year distance to the median distance to other same-side batters is 0.76–0.81 in every group. By Storey's π₀, an estimated 88–91% of batter × season-pair × group cells are closer to the batter's own previous season than the other-batter reference predicts.
- **Individually, only a few batters can be singled out.** After Benjamini–Hochberg false discovery rate (FDR) control at q < 0.05, three of 1,086 batter-side × zone-group combinations pass the "consistent and distinctive" test: Aaron Judge (center to pull-center, all four season pairs), Yadiel Hernández, and José Caballero. Not passing does not mean a batter is inconsistent: the test also needs a profile that differs from other batters'.
- **Change is small.** No batter × zone cell shows an FDR-significant change in any analysis. In the 2D Wasserstein study the share of cells with unadjusted p < 0.05 (0.3–4%) is at or below the 5% expected if no batter changed. The zone-group change test rejects more often (11–15% unadjusted), and the observed distances sit slightly above sampling noise, so small changes exist in aggregate but are too small to attribute to individual batters with one or two seasons of data.
- **How much a batter changes is not itself a stable trait.** With fixed-size samples and non-overlapping season pairs, the correlation between a batter's W2D in one season pair and the next is r = 0.12–0.16 in zones 2–4. A null in which no batter changes gives about the same r (0.13–0.19), because batters with more spread-out batted balls have larger W2Ds in both pairs. The earlier, uncorrected estimate (r = 0.40–0.57 in zones 2–4) came mostly from sample size and a shared season. The same holds for groups of two adjacent zones.

The [statistical terms](#statistical-terms) section defines each quantity used here. Current state and open issues: [`status.md`](status.md).

## Analyses

| Analysis | Spray split | Distance | Seasons | Details |
| --- | --- | --- | --- | --- |
| 1. First version | 3 buckets: left, center, right (not adjusted for handedness) | 1D Wasserstein on raw EV and LA, combined | 2015–2025 | [below](#1-first-version-three-buckets) |
| 2. 2D Wasserstein (W2D) study | 5 zones of 18°, and pull/center/opposite by handedness | 2D Wasserstein on EV × LA, z-scored within each batter-season; permutation tests | 2021–2025 | [below](#2-2d-wasserstein-study-zones-and-directions) |
| 3. Zone-group experiment | 4 overlapping groups of two adjacent zones, mirrored so zone 1 is the pull line | 2D Wasserstein on EV × LA scaled by league SD, fixed 100-ball subsamples; self-vs-others and change tests | 2021–2025, regular season | [below](#3-zone-group-experiment); full write-up in [`docs/zone_group_experiment.md`](docs/zone_group_experiment.md) |
| 4. W2D stability experiment | 5 single zones, and the 4 zone groups of analysis 3, mirrored so zone 1 is the pull line | Fixed-K 2D Wasserstein in league-SD units; correlation across non-overlapping season pairs against a no-change permutation null | 2021–2025, regular season | [below](#4-w2d-stability-experiment) |

Side experiments: a 3D EV × LA × spray tensor profile compared with Pearson r and cosine similarity (`experiments/tensor_profile.py`, 2021–2024), an earlier Bhattacharyya-distance analysis (results only, the script is lost), a one-batter demo (`experiments/arraez_demo.py`), and xRV heatmaps by EV and LA (`experiments/xrv/`).

The article [`outputs/constant_hit.docx`](outputs/constant_hit.docx) is the write-up of the 2D Wasserstein study.

## Statistical terms

- **Wasserstein distance** (earth mover's distance): the smallest average distance the batted balls of one sample must be moved to turn it into the other sample. It is a distance, not a similarity: 0 means identical samples, and larger means less similar. Two samples from the *same* distribution still have a positive expected distance that shrinks as the samples grow, so raw distances are biased upward for small samples and are not comparable across sample sizes. 1D: computed separately for EV or LA. 2D (W2D): computed on the joint EV × LA points with Euclidean ground distance.
- **Standardized units.** EV and LA are on different scales, so W2D is computed after dividing each by a standard deviation (SD). In the W2D study each batter-season is z-scored with its own mean and SD over all of that season's balls in play; a W2D of 0.3 means points move 0.3 of the batter's own SD on average. At league-typical spreads (EV SD ≈ 13.9 mph, LA SD ≈ 27.6°), 0.3 SD is about 4 mph along EV alone or 8° along LA alone. In the zone-group experiment EV and LA are divided by those league SDs instead, so a change in a batter's overall level stays in the distance.
- **Null hypothesis (H0) and p-value.** The p-value is the probability, computed assuming H0, of a statistic at least as extreme as the one observed. It is not the probability that H0 is true. A p-value above the threshold means the data are compatible with H0. It is not evidence that H0 is true, especially when the test has low power.
- **Permutation test.** Pool the batted balls of both seasons, shuffle the season labels, recompute the distance B times, and set p = (number of permuted distances ≥ observed + 1) / (B + 1). This tests H0: both seasons come from the same EV × LA distribution. With B = 200 the smallest attainable p is 1/201 ≈ 0.005.
- **Nominal level, "chance level".** If H0 is true in every cell, a calibrated test gives p < 0.05 in about 5% of cells. A rejection rate near 5% is what chance alone produces. A rate well below 5% means the test is conservative, and a rate above 5% suggests some H0 are false.
- **Benjamini–Hochberg (BH) FDR and q-value.** With many cells tested, BH controls the false discovery rate: the expected share of false positives among the cells declared significant. A cell's q-value is the smallest FDR level at which it would be declared significant; "q < 0.05" means it is significant at an FDR of 5%. With p-values bounded below by 1/(B + 1), BH can only reject when many cells reach that bound: at B = 200 and about 2,400–3,400 cells, at least about 10% of cells.
- **Storey's π₀.** An estimate of the share of cells in which H0 is true, from the density of p-values above λ = 0.5. 1 − π₀ estimates the share of non-null cells. It does not identify which cells.
- **Noise baselines.** *Within-season bootstrap* (W2D study): the distance between two resamples of one season, of the same sizes as the observed pair; the distance expected with no change. *Split-half noise* (zone-group experiment): the distance between two disjoint 100-ball halves of one batter-season.
- **Fixed-K subsampling.** Drawing the same number K of batted balls from each season before computing W2D removes the dependence of W2D on sample size, so distances are comparable across batters. The observed statistic is the mean over several draws.
- **Westfall–Young min-p** and **Cauchy combination** (zone-group experiment): adjust p-values for dependence between overlapping zone groups, and combine one batter's p-values across season pairs. Details are in [`docs/zone_group_experiment.md`](docs/zone_group_experiment.md).
- **Pearson r:** the strength of a *linear* association between two variables, from −1 to 1; r² is the share of variance explained by a linear fit. It says nothing about cause, and it can be driven by a shared confounder such as sample size.
- **Cosine similarity:** the cosine of the angle between two flattened profile vectors. 1 means the same shape up to scale.
- **Bhattacharyya distance:** −ln of the overlap coefficient Σ√(p·q) between two binned distributions. 0 means identical.

## 1. First version: three buckets

1. **Preprocessing** (`src/constant_hit/analysis.py`): keep balls in play, compute the spray angle from the hit coordinates, and bucket it into left (−45° to −15°), center, and right (15° to 45°).
2. **Sample size:** a batter–season–bucket group needs at least 50 batted balls (`MIN_HITS` in `scripts/run_analysis.py`).
3. **Distance:** the 1D Wasserstein distance for EV (mph) and for LA (degrees) between consecutive seasons, combined as √(W_EV² + W_LA²). The value mixes mph and degrees, so it weights a 1 mph change the same as a 1° change.
4. **Extremes:** plot the smallest and largest distances.

**Result.** Across 8,638 batter–bucket–season-pair comparisons from 2015–2025, the smallest combined distances are Yadier Molina to center (2017–18, 1.39), Bryce Harper to right (2024–25, 1.48), and Anthony Rendon to center (2018–19, 1.52). These are the smallest distances, not tested against noise. Because the distance is biased upward for small samples, a small distance also partly reflects a large sample. All results are in [`outputs/tables/wasserstein_results.csv`](outputs/tables/wasserstein_results.csv).

**Note on the threshold:** `wasserstein_results.csv` was produced with a minimum of 25 batted balls, but `run_analysis.py` now requires 50. With 50, the table keeps 5,452 of its 8,638 rows. The three smallest distances are unchanged, but the three largest become Jonathan Lucroy, Raimel Tapia, and Jonah Heim instead of Nick Ahmed, Luis García, and Adalberto Mondesí. `outputs/figures/wasserstein/` holds the largest-distance figures from both runs.

## 2. 2D Wasserstein study: zones and directions

**Data.** Statcast 2021–2025 season files downloaded with `pybaseball` (1 March to 31 October, so spring-training and postseason games are included). Bunts and rows missing EV, LA, or hit coordinates are excluded.

**Method.**

1. **Spray zones** (`src/spray_w2d/zones.py`): five 18° zones from −45° to +45° (zone 1 = left field). Pull is zones 1–2 for right-handed batters and 4–5 for left-handed batters, opposite field the reverse, and center is zone 3.
2. **Standardization:** EV and LA are z-scored within each batter-season (see [standardized units](#statistical-terms)).
3. **Distance** (`src/spray_w2d/wasserstein.py`): exact W2D between a batter's season N and season N+1 points in a zone or direction, with POT.
4. **Tests:**
   - Full-sample permutation test, beside a within-season bootstrap noise baseline. By direction: `scripts/w2d/w2d_distribution_by_side.py`, at least 50 balls per direction. By zone: `scripts/w2d/w2d_distribution_by_zone.py`, at least 30 balls in zones 1 and 5 and 50 in zones 2–4. Both use B = 200, and BH is applied over all cells.
   - Fixed-K test (`scripts/w2d/w2d_consistency_all.py`): both seasons subsampled to K = 60 balls. The observed W2D is the mean of 10 subsample W2Ds, and the null is 200 permuted K/K splits. BH is applied over all cells. "Consistent" in the output means only that H0 was not rejected (q ≥ 0.05).
5. **Correlates** (`scripts/w2d/run_w2d_correlation.py`, `w2d_vs_statmean.py`): Pearson r between W2D and batters' Savant batting and swing metrics.

**Results** (from the tables in `data/processed/` and the figures in `outputs/w2d/figures/wasserstein/`):

| Test | Cells | Unadjusted p < 0.05 | BH q < 0.05 |
| --- | --- | --- | --- |
| By direction, full sample | 2,823 (pull 1,209, center 735, oppo 879) | 1.5% pull, 2.0% center, 2.8% oppo | 0 |
| By zone, full sample | 3,421 | 2.3–4.0% by zone | 0 |
| Fixed K = 60 | 2,448 | 0.3% | 0 |

- **No individual change is detected.** No cell is significant after FDR control. The unadjusted rejection rates are at or below the 5% expected if no batter changed, so the data give no evidence of individual-level change. This does not show that the distributions are identical:
  - The tests have limited power at these sample sizes.
  - At B = 200, BH could not reject unless about 10% of cells reached the minimum p.
  - The fixed-K test is conservative, because its observed statistic is an average of 10 draws compared with single-draw null values (see `status.md`).
- **Aggregate distances sit above noise.** The median observed W2D (pull 0.302, center 0.361, oppo 0.350) lies to the right of the within-season bootstrap distribution in every direction. Typical year-to-year distances are therefore somewhat larger than pure resampling noise: small changes exist in aggregate, below what a single cell can detect.
- **Correlates are confounded by sample size.** As reported in the article, Pearson r between full-sample W2D and the smaller season's batted-ball count is −0.76 (pull), −0.64 (oppo), and −0.55 (center); r² ≈ 0.30–0.58 of W2D's variance is linearly associated with sample size, consistent with the small-sample bias of W2D. No batting or swing metric reaches |r| above about 0.2–0.3, and these correlations are not adjusted for sample size.

**Data note:** the article describes the normalization as a 0–1 scale; the code uses per-batter-season z-scores, which is what this README describes.

## 3. Zone-group experiment

`experiments/zone_groups/zone_group_w2d.py` uses four groups of two adjacent zones: G1 = 5&4 (opposite-field side), G2 = 4&3, G3 = 3&2, and G4 = 2&1 (pull side). Left-handed batters are mirrored so that zone 1 is always the pull line.
- **Data:** regular-season games, 2021–2025. A batter needs at least 100 balls in the group in both seasons of a pair, which leaves 2,407 cells.
- **Statistic:** the mean of 10 exact W2Ds between 100-ball subsamples, in league-SD units.
- **Self-vs-others test:** H0 says that the batter's season N+1 is no closer to their season N than another same-side batter's season N+1 is.
- **Change test:** a within-zone permutation test of H0 "same distribution in both seasons", with B = 1,000.
- **Combining and multiplicity:** p-values are adjusted for overlapping groups, combined across season pairs, and BH-corrected per group.

| Measure | G1 5&4 | G2 4&3 | G3 3&2 | G4 2&1 |
| --- | --- | --- | --- | --- |
| Median d_self ÷ median d_others | 0.758 | 0.774 | 0.806 | 0.807 |
| Self vs others: BH-significant batter-sides | 0 | 2 | 1 | 0 |
| Change test: cells with unadjusted p < 0.05 | 13.9% | 14.8% | 12.5% | 11.3% |
| Change test: BH-significant batter-sides | 0 | 0 | 0 | 0 |

A batter's own year-to-year distance exceeds same-season split-half noise by only 0.016 on average (671 matched cells). The league as a whole does not drift: the league's season-to-season distance equals its same-season noise within 0.006. Method, calibration checks, sample sizes, and limitations: [`docs/zone_group_experiment.md`](docs/zone_group_experiment.md).

## 4. W2D stability experiment

**Question:** is the size of a batter's year-to-year change in a zone stable, so that a batter who changed a lot from N to N+1 also changes a lot from N+2 to N+3?

`scripts/w2d/w2d_zone_corr.py` answered this by correlating W2D(N→N+1) with W2D(N+1→N+2) per batter and zone (r = 0.24–0.57 by zone at ≥ 50 balls). That design has three problems:
- Full-sample W2D shrinks as samples grow, and playing time carries over between years, so sample size alone produces a positive r.
- The two distances share season N+1.
- Zones are not mirrored for handedness.

`experiments/w2d_stability/w2d_stability.py` corrects all three:
- **Data:** regular season, 2021–2025, the same data as the zone-group experiment. Zones are mirrored so zone 1 is the pull line.
- **Statistic:** each W2D is the mean of 10 exact W2Ds between K-ball subsamples, in league-SD units.
- **Season pairs:** they do not overlap (2021–22 with 2023–24, and 2022–23 with 2024–25). A cell is a batter-side × zone × pair of pairs, with at least K balls in the zone in all four seasons.
- **Null:** within each season pair, the season labels of the batter's balls are permuted, keeping each season's size, and the statistic is recomputed exactly. This is a world where no batter changes, but each keeps their own spread, and spread alone makes subsample W2Ds correlate across pairs.
- **Test:** one-sided p = share of 200 null replicates with r ≥ observed. Observed r gets a 95% bootstrap interval that resamples batter-sides.
- **Validation:** `tests/test_w2d_stability.py` checks the method on synthetic data. With no change, the observed r matches the null. When change size persists, the observed r is above the null. When change occurs but does not persist, it is below.

Results at K = 30 (main run) and K = 50:

| Zone | Cells (K = 30) | r observed (95% CI) | r null mean | p | Cells (K = 50) | r observed | r null mean | p | Uncorrected r (same data) | r(uncorrected W2D, n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 pull line | 206 | 0.04 (−0.07, 0.16) | 0.16 | 0.97 | 45 | 0.33 | 0.13 | 0.08 | 0.19 | −0.34 |
| 2 pull | 391 | 0.12 (0.02, 0.23) | 0.13 | 0.57 | 275 | 0.12 | 0.12 | 0.48 | 0.46 | −0.52 |
| 3 center | 319 | 0.16 (0.05, 0.27) | 0.19 | 0.75 | 183 | 0.14 | 0.18 | 0.76 | 0.36 | −0.47 |
| 4 oppo | 270 | 0.13 (0.02, 0.25) | 0.17 | 0.76 | 151 | 0.12 | 0.17 | 0.68 | 0.47 | −0.43 |
| 5 oppo line | 39 | 0.23 (−0.08, 0.52) | 0.20 | 0.47 | 1 | – | – | – | 0.70 (4 cells) | 0.17 |
| Pooled (centered by zone) | 1,225 | 0.12 (0.05, 0.19) | 0.17 | 0.94 | 655 | 0.14 | 0.15 | 0.62 | 0.41 | −0.46 |

"Uncorrected" applies the `w2d_zone_corr.py` design to this data: full-sample W2D, overlapping pairs, at least 50 balls, in league-SD units and with mirrored zones.

Interpretation:
- **Sample size and the shared season explain most of the earlier correlation.** On the same data, the uncorrected design gives r = 0.36–0.47 in zones 2–4, and its W2D correlates with the smaller season's sample size at r = −0.43 to −0.52. With fixed K and non-overlapping pairs, r falls to 0.12–0.16.
- **The remaining correlation is what spread alone produces.** In zones 2–4 the observed r is at or below the no-change null mean, and no zone has p < 0.05 at either K. The positive r means that batters whose batted balls in a zone are more spread out have larger subsample W2Ds in every pair. It does not show that the size of a batter's change persists.
- **Size of what is ruled out.** The upper ends of the 95% intervals in zones 2–4 (0.23–0.27) are at most about 0.1 above the null means, so a stable-change component larger than about +0.1 in r is not supported. A smaller one cannot be excluded.
- **Edge zones are unreliable.** Zone 1 gives r below the null at K = 30 (−0.12) but above it at K = 50 (+0.20, p = 0.08, 45 cells). Zone 5 has too few cells. Neither is evidence of stability.
- This agrees with the zone-group change test: batters do change a little from year to year, but how much one batter changes in one pair of seasons does not predict how much they change in the next.

**Zone groups** (`--unit group`): the same analysis on the four groups of two adjacent zones from the zone-group experiment (G1 = 5&4 opposite-field side, G2 = 4&3, G3 = 3&2, G4 = 2&1 pull side), at K = 100 (the zone-group setting) and K = 50. "p" is the planned one-sided test for persistence (observed r above the null); "p lower" is the opposite tail, computed after seeing the results.

| Group | Cells (K = 100) | r observed (95% CI) | r null mean | p | p lower | Cells (K = 50) | r observed (95% CI) | r null mean | p | p lower | Uncorrected r | r(uncorrected W2D, n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 5&4 (oppo) | 61 | 0.22 (0.01, 0.42) | 0.19 | 0.42 | 0.58 | 215 | 0.05 (−0.10, 0.20) | 0.20 | 1.00 | 0.005 | 0.53 | −0.54 |
| G2 4&3 | 164 | 0.13 (−0.03, 0.28) | 0.22 | 0.91 | 0.10 | 349 | 0.21 (0.11, 0.31) | 0.20 | 0.40 | 0.61 | 0.54 | −0.62 |
| G3 3&2 | 237 | 0.12 (0.00, 0.22) | 0.19 | 0.84 | 0.16 | 402 | 0.17 (0.07, 0.27) | 0.19 | 0.68 | 0.32 | 0.55 | −0.65 |
| G4 2&1 (pull) | 194 | 0.17 (0.04, 0.29) | 0.15 | 0.41 | 0.60 | 364 | 0.06 (−0.05, 0.17) | 0.17 | 0.98 | 0.025 | 0.51 | −0.65 |
| Pooled (centered by group) | 656 | 0.15 (0.06, 0.23) | 0.18 | 0.83 | 0.17 | 1,330 | 0.12 (0.06, 0.18) | 0.19 | 1.00 | 0.005 | 0.53 | −0.61 |

- **Same answer as single zones.** No group shows persistence of change size: p ≥ 0.40 in every group at both K. The uncorrected design gives r = 0.51–0.55, and its W2D correlates with sample size at r = −0.54 to −0.65. With fixed K and non-overlapping pairs, r is 0.05–0.22, at or below the no-change null.
- **Size of what is ruled out.** At K = 50 the upper ends of the 95% intervals are at most 0.11 above the null means (G2), so a stable-change component above about +0.1 in r is not supported. At K = 100, G1 (61 cells) and G4 have wider intervals and cannot rule out up to about +0.23 and +0.14.
- **Exploratory: the edge groups at K = 50 fall below the null.** In G1 (p lower = 0.005, the smallest possible with 200 replicates) and G4 (0.025), the observed r is lower than a world without change gives. In `tests/test_w2d_stability.py` that is the signature of change that occurs but whose size does not persist. This was not a planned test. About 20 lower-tail p-values were computed across the runs (zone 1 at K = 30 also has 0.04) with no multiplicity correction, and the pattern does not appear at K = 100. Treat it as a lead, not a finding.

Limitations: requiring K balls in all four seasons keeps only batters with steady playing time in a zone (about 130–235 batter-sides per zone at K = 30). The two pairs of pairs share three seasons, so cells from one batter are not independent; the null and the batter-clustered bootstrap keep that structure. The test is one-sided, for persistence.

## Reproduce

Requires Python 3.12 and network access to Baseball Savant. Each step overwrites its earlier outputs.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

First version:

```powershell
.\.venv\Scripts\python.exe scripts\download_statcast.py
.\.venv\Scripts\python.exe scripts\run_analysis.py
```

2D Wasserstein study:

```powershell
.\.venv\Scripts\python.exe scripts\w2d\fetch_statcast.py
.\.venv\Scripts\python.exe scripts\w2d\w2d_consistency_all.py
.\.venv\Scripts\python.exe scripts\w2d\w2d_distribution_by_side.py
.\.venv\Scripts\python.exe scripts\w2d\w2d_distribution_by_zone.py
.\scripts\w2d\run.ps1
```

Zone-group experiment (about 16 minutes on 12 cores). It reads Statcast pitch-by-pitch parquet files laid out as `<dir>/<year>/*/statcast_*.parquet`:

```powershell
.\.venv\Scripts\python.exe experiments\zone_groups\zone_group_w2d.py --statcast-dir <dir>
```

W2D stability experiment (1–2 minutes per run on 12 cores; same data as the zone-group experiment):

```powershell
.\.venv\Scripts\python.exe experiments\w2d_stability\w2d_stability.py --statcast-dir <dir> --k 30
.\.venv\Scripts\python.exe experiments\w2d_stability\w2d_stability.py --statcast-dir <dir> --k 50
.\.venv\Scripts\python.exe experiments\w2d_stability\w2d_stability.py --statcast-dir <dir> --unit group --k 100
.\.venv\Scripts\python.exe experiments\w2d_stability\w2d_stability.py --statcast-dir <dir> --unit group --k 50
```

| Step | Writes |
| --- | --- |
| `download_statcast.py` | `data/raw/statcast_raw.csv` (appends year by year) |
| `run_analysis.py` | `outputs/tables/wasserstein_results.csv`, `outputs/figures/wasserstein/` |
| `experiments/tensor_profile.py` | `outputs/tables/ytoy_results.csv`, `outputs/figures/tensor/` |
| `scripts/w2d/fetch_statcast.py` | `data/raw/statcast_<year>_raw.parquet` |
| W2D analysis scripts | tables in `data/processed/`, figures in `outputs/w2d/figures/wasserstein/` |
| `zone_group_w2d.py` | `outputs/zone_groups/` (tables, figures, run log, settings) |
| `w2d_stability.py` | `outputs/w2d_stability/` (per-cell W2Ds, null correlations, summary, figure, and settings for each run; group runs are tagged `groups_k<K>`) |

Some W2D scripts ask for minimum sample sizes while they run: `w2d_distribution_by_side.py`, `w2d_distribution_by_zone.py`, `run_w2d_correlation.py` (launched by `run.ps1`/`run.sh`), `run_zone_w2d.py`, `pull_oppo_w2d.py`, and `w2d_zone_corr.py`. The stored outputs used 50 per direction and 30/50 per zone. Run times were not recorded, except for the zone-group experiment.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/constant_hit/` | First version: preprocessing and 1D Wasserstein distance |
| `src/spray_w2d/` | Spray zones and 2D Wasserstein distance |
| `scripts/` | First version: download and main analysis |
| `scripts/w2d/` | 2D Wasserstein study: data fetch and analyses |
| `experiments/` | Tensor profile, Arráez demo, xRV heatmaps (`xrv/`), zone-group experiment (`zone_groups/`), W2D stability experiment (`w2d_stability/`) |
| `data/` | Inputs and processed tables; see [`data/README.md`](data/README.md) |
| `outputs/tables/`, `outputs/figures/` | First version, tensor, and Bhattacharyya results |
| `outputs/w2d/figures/` | 2D Wasserstein study figures (`wasserstein/`) and xRV heatmaps (`sensitivity/`) |
| `outputs/zone_groups/` | Zone-group experiment tables, figures, run log, and settings |
| `outputs/w2d_stability/` | W2D stability experiment tables, figures, run logs, and settings |
| `outputs/constant_hit.docx` | Article on the 2D Wasserstein study |
| `docs/` | Zone-group experiment write-up |
| `tests/` | Tests for the distance functions, zones, zone-group helpers, and the W2D stability method |
| `status.md` | State of each study, history, and open issues |

## Code map

| File | Role |
| --- | --- |
| `src/constant_hit/analysis.py` | Preprocessing and 1D Wasserstein distance |
| `scripts/download_statcast.py` | Downloads Statcast (pybaseball cache) to `data/raw/statcast_raw.csv` |
| `scripts/run_analysis.py` | Season-to-season distance per batter and bucket; writes `outputs/tables/wasserstein_results.csv` and plots of the extremes |
| `src/spray_w2d/wasserstein.py` | `standardize_points()`, `wasserstein_2d()` |
| `src/spray_w2d/zones.py` | Spray-angle zones and field sides |
| `scripts/w2d/_paths.py` | Project paths; `ensure_directories()` |
| `scripts/w2d/fetch_statcast.py` | Downloads Statcast seasons to `data/raw/statcast_<year>_raw.parquet` |
| `scripts/w2d/w2d_consistency_all.py` | Fixed-K permutation test for all batters (pull/center/oppo) |
| `scripts/w2d/w2d_distribution_by_side.py` | Full-sample permutation test and noise baseline by direction |
| `scripts/w2d/w2d_distribution_by_zone.py` | Full-sample permutation test and noise baseline by zone (1–5) |
| `scripts/w2d/w2d_consistency_tables.py` | PNG table of the smallest and largest W2D cells per direction |
| `scripts/w2d/w2d_vs_statmean.py` | W2D against the two-season mean of each metric |
| `scripts/w2d/w2d_zone_corr.py` | Correlation of W2D(N→N+1) with W2D(N+1→N+2) by zone (uncorrected; see section 4) |
| `scripts/w2d/pitcher_w2d.py` | Year-to-year W2D for pitchers' allowed batted balls |
| `scripts/w2d/run_w2d_correlation.py`, `run_zone_w2d.py`, `pull_oppo_w2d.py` | Other W2D analyses; `run.ps1`/`run.sh` launch the first |
| `experiments/tensor_profile.py` | 3D tensor profile and its year-to-year correlation |
| `experiments/arraez_demo.py` | Luis Arráez: observed W2D against noise and permutation references |
| `experiments/xrv/xrv_heatmap.py` | xRV heatmaps by EV and LA (needs an untracked input; see `status.md`) |
| `experiments/zone_groups/zone_group_w2d.py` | Zone-group experiment |
| `experiments/w2d_stability/w2d_stability.py` | W2D stability experiment (imports the loader and exact W2D from `zone_group_w2d.py`) |
| `tests/test_analysis.py`, `test_wasserstein.py`, `test_zone_groups.py`, `test_w2d_stability.py` | Tests |

## Limitations

- Raw Wasserstein distances are biased upward for small samples. The first version and the full-sample W2D analyses do not correct for this; the fixed-K tests do.
- The first version compares EV and LA separately, so it ignores how they move together, and it adds mph and degrees as if they were the same unit.
- The first version does not adjust spray direction for batter handedness.
- The 2020 season is short, so pairs involving 2020 have small samples.
- Non-rejection of "no change" is not evidence of consistency; the tests have limited power with one season of batted balls per zone.
- The "consistent and distinctive" test cannot identify a consistent batter whose profile resembles many others'.
- The studies read different Statcast copies with different game-type filters (see `status.md`).

## References

- Villani, C. *Optimal Transport: Old and New*. Springer, 2009.
- Flamary, R. et al. POT: Python Optimal Transport. *JMLR* 22(78), 2021.
- Benjamini, Y. and Hochberg, Y. Controlling the false discovery rate. *JRSS B* 57(1), 1995.
- Storey, J. D. A direct approach to false discovery rates. *JRSS B* 64(3), 2002.
- Westfall, P. H. and Young, S. S. *Resampling-Based Multiple Testing*. Wiley, 1993.
- Liu, Y. and Xie, J. Cauchy combination test. *JASA* 115(529), 2020.
- Phipson, B. and Smyth, G. K. Permutation p-values should never be zero. *SAGMB* 9(1), 2010.
- Baseball Savant, Statcast search and batted-ball metrics.

## License

[MIT](LICENSE).
