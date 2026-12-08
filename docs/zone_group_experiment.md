# Zone-group experiment

Code: [`experiments/zone_groups/zone_group_w2d.py`](../experiments/zone_groups/zone_group_w2d.py). Outputs: [`outputs/zone_groups/`](../outputs/zone_groups/). Statistical terms are defined in the [README glossary](../README.md#statistical-terms).

**Question.** Within groups of two adjacent spray zones, does an individual batter keep a recognisably consistent batted-ball (EV × LA) distribution from one season to the next?

All settings were fixed before the run, except two changes marked "after the first run" that were made before the final run.

## Method

| Item | Setting |
| --- | --- |
| Data | Shared Statcast `07_Datasets/01_Statcast/raw/pitch_by_pitch/`, 2021–2025, `game_type == "R"` only. Bunts, rows missing EV/LA/hit coordinates, and spray angles outside ±45° removed: 600,794 batted balls. |
| Zones | Five 18° zones (bins −45, −27, −9, 9, 27, 45; the existing spray-angle formula). Left-handed batters mirrored (z' = 6 − z) so zone 1 is always the pull line. |
| Groups | G1 = 5&4 (opposite-field side), G2 = 4&3, G3 = 3&2, G4 = 2&1 (pull side). Adjacent groups share one zone. |
| Unit | Batter × batting side; switch hitters count once per side. |
| Units of W2D | EV ÷ 13.93 mph and LA ÷ 27.59°, the league SDs pooled over 2021–2025. No per-batter or per-season standardization, so real level changes stay in the distance. |
| Eligibility | ≥ 100 balls in the group in both seasons of a pair. Season pairs 2021–22, 22–23, 23–24, 24–25. |
| Statistic | T = mean of 10 exact W2Ds between random 100-ball subsamples of each side. Fixed K removes the dependence of W2D on sample size. |
| Main test: self vs others | For batter i: d_self = T(i season N, i season N+1); reference d_j = T(i season N, j season N+1) for every other same-side batter j with ≥ 100 balls in the group in N+1 (31–172 references, median 130). H0: i's season N+1 is no closer to i's season N than another batter's is. p = lower-tail probability of log d_self under the Student-t predictive distribution of a new value, given a normal model fitted to the log d_j (equivalently, a log-normal model for d_j). *After the first run:* rank p-values cannot fall below 1/(references + 1) ≈ 0.011, below which BH could never reject, so the parametric tail replaced them; rank p-values are kept in the table. |
| Beside it: change test | H0: in each zone, the batter's season-N and season-N+1 batted balls come from the same EV × LA distribution. Season labels permuted within each zone (zone counts kept), the same permutation for all four groups, B = 1000; the null statistic uses the same 10-subsample mean as the observed one. |
| Overlap of groups | Adjacent groups share a zone, so a batter's p-values across groups are dependent. Change test: Westfall–Young single-step min-p across the batter's groups (the adjusted p is the share of permutations whose smallest p across groups is at most the observed p). Self vs others: the same min-p idea, with the correlation between groups estimated from the pseudo-selves (each reference batter scored against the rest) and the probability taken from a multivariate normal. |
| Across season pairs | Cauchy combination of the overlap-adjusted p-values (mean of tan((0.5 − p)π), referred to a standard Cauchy; approximately valid at small significance levels when the p-values are dependent, Liu & Xie 2020), each p capped at 0.9. *After the first run:* uncapped Cauchy returns ≈ 1 whenever one pair has p ≈ 1, which happened in 14% of change-test batter-groups. In simulation (k = 1–4 p-values, correlation 0–0.9) the capped version's type I error rate (size) is 0.088–0.114% at α = 0.001 and 0.98–1.14% at α = 0.01, but up to 5.8% at α = 0.05. |
| Multiplicity | Benjamini–Hochberg false discovery rate (FDR) control at q < 0.05 across batters, separately for each group (and, per cell, within each pair × group). |
| Baselines | (a) Split-half noise: two disjoint 100-ball subsamples from one batter-season, mean of 10 (only batter-season-groups with ≥ 200 balls). (b) Other batters: the d_j distribution. (c) League shift: league season N vs N+1 at K = 100 (200 repeats) against league same-season noise. |
| Reproduction | Seed 0 via `SeedSequence([0, ...])` per task; 12 processes; 959 s. `.\.venv\Scripts\python.exe experiments\zone_groups\zone_group_w2d.py`. Settings saved in `outputs/zone_groups/logs/zone_group_w2d_settings.json`. |

W2D is computed exactly with `scipy.optimize.linear_sum_assignment`. For two equal-size samples with uniform weights the optimal transport plan is a permutation, so the value equals POT's `ot.emd2` (checked to 1e-15; `tests/test_zone_groups.py`) and is about 2.5× faster. A GPU was not used: exact transport in POT is CPU-only, and GPU Sinkhorn distances would change the statistic.

## Sample

| Group | Cells (batter-side × pair) | Batter-sides |
| --- | --- | --- |
| G1 5&4 (oppo) | 267 | 133 |
| G2 4&3 | 615 | 282 |
| G3 3&2 | 824 | 357 |
| G4 2&1 (pull) | 701 | 314 |

Total 2,407 cells from 831 batter-side × pair combinations (200–216 per pair). Of the 1,086 batter-side × group combinations, 421 have one eligible pair, 245 two, 184 three, and 236 four.

## Results

| Measure | G1 5&4 | G2 4&3 | G3 3&2 | G4 2&1 |
| --- | --- | --- | --- | --- |
| Mean own year-to-year W2D (d_self) | 0.371 | 0.367 | 0.364 | 0.366 |
| Mean of median W2D to other batters | 0.485 | 0.471 | 0.455 | 0.456 |
| Median d_self ÷ median d_others | 0.758 | 0.774 | 0.806 | 0.807 |
| Split-half noise, matched cells (n) | 0.326 (9) | 0.343 (145) | 0.347 (362) | 0.348 (155) |
| d_self on the same matched cells | 0.351 | 0.361 | 0.364 | 0.359 |
| Change-test null mean | 0.354 | 0.349 | 0.350 | 0.352 |
| League shift / league noise | 0.373 / 0.373 | 0.364 / 0.365 | 0.367 / 0.361 | 0.363 / 0.361 |
| Self vs others: cells with p < 0.05 (parametric; rank) | 27.0%; 31.1% | 30.7%; 37.4% | 25.5%; 36.2% | 24.8%; 34.0% |
| Self vs others: cells with overlap-adjusted p < 0.05 | 9.4% | 13.2% | 12.0% | 10.8% |
| Self vs others: batter-sides with combined p < 0.05 | 11.3% | 12.1% | 12.9% | 9.2% |
| Self vs others: BH-significant batter-sides | 0 | 2 | 1 | 0 |
| Change test: cells with p < 0.05 (raw; adjusted) | 13.9%; 4.5% | 14.8%; 7.2% | 12.5%; 6.2% | 11.3%; 5.6% |
| Change test: median observed ÷ null mean | 1.022 | 1.021 | 1.015 | 1.016 |
| Change test: BH-significant batter-sides | 0 | 0 | 0 | 0 |
| Spearman, smaller n vs p (self vs others; change) | −0.07; −0.07 | −0.06; 0.02 | −0.06; −0.02 | −0.12; 0.10 |

Calibration of the parametric self-vs-others p: among pseudo-selves, where H0 holds by construction, 3.8%, 3.2%, 2.5%, 2.5% fall below 0.05 (G1–G4), against the nominal 5%. The parametric p is therefore slightly conservative (it rejects a true H0 less often than the nominal rate). It agrees with the rank p (Spearman 0.96–0.97).

Population-level estimates (Storey's π₀, λ = 0.5, all groups pooled). π₀ estimates the share of cells in which H0 is true, from the density of p-values above λ. Self vs others: π₀ = 0.09 (parametric) and 0.12 (rank), so an estimated 88–91% of cells are non-null, i.e. the batter's season N+1 is closer to their own season N than the other-batter reference predicts. Change test: π₀ = 0.75, so an estimated quarter of cells have some change in distribution. These are estimates of shares; they do not say which cells.

Paired with the split-half baseline (671 cells), d_self exceeds the same batter-season's split-half noise by 0.016 on average, and in 60.7% of cells.

BH-significant batter-sides on the self-vs-others test:

| Batter | Side | Group | Pairs | Combined p | q |
| --- | --- | --- | --- | --- | --- |
| Aaron Judge | R | G3 3&2 (center to pull-center) | 4 | 6.6e-5 | 0.024 |
| Yadiel Hernández | L | G2 4&3 | 1 (2021–22) | 1.05e-4 | 0.028 |
| José Caballero | R | G2 4&3 | 1 (2024–25) | 2.0e-4 | 0.028 |

Next closest (q < 0.16, not significant): Giancarlo Stanton G4, Aaron Judge G4 (q = 0.075 each), Steven Kwan G2, Nick Allen G2, Luis Arráez G2 (q = 0.158). Judge's G3 cells have d_self 0.33–0.41 against a median d_others of 0.66–0.83 in all four pairs.

## Interpretation

- **Consistency holds at the population level.** In every group, the median ratio of a batter's own season-to-season distance to the median distance to other same-side batters is 0.76–0.81 (19–24% smaller), and the estimated share of non-null cells is about 9 in 10. Own-season distance is barely above same-season sampling noise (+0.016). Batted-ball profiles within a direction are largely stable and batter-specific.
- **Individual verdicts are rare and favour distinctive hitters.** Only 3 of 1,086 batter-side × group combinations pass FDR. The self-vs-others test asks for consistency *and* distinctiveness: a perfectly consistent batter whose profile resembles many others cannot be told apart from them. Aaron Judge passes because his profile is far from everyone else's (median d_others 0.66–0.83, against 0.46 typical). Failing the test is not evidence of inconsistency.
- **Small changes are detectable in aggregate.** The change test's raw rejection rate (11–15%) exceeds the 5% expected when every H0 is true (π₀ = 0.75), and the median observed W2D is 1.5–2.2% above the no-change null mean. No single batter's change is large enough to survive FDR.
- **No league drift.** League shift between seasons equals league same-season noise at K = 100 (difference ≤ 0.006), so batter-level differences are not a league-wide effect.
- **Direction.** Differences between groups are small. The opposite-field side groups (G1, G2) show the lowest d_self ÷ d_others (0.76–0.77), i.e. slightly more distinctive profiles than the pull side (0.81). G1 has the fewest eligible batters (133), so it has the least power.
- **Against the pre-run hypothesis** (G2/G3 more detectable consistency than G1/G4; change tests near chance): not supported. Detection rates do not follow the larger-sample groups (G3 is among the lowest), and change tests reject above chance. The W2D study's below-nominal change rate may partly come from its conservative fixed-K test (see the README); that is an inference, not tested.

## Limitations

- The design cannot single out a consistent batter whose profile is typical; individual results mean "consistent and distinctive".
- K = 100 excludes batters with fewer balls in a group (G1/G4 lose about 30% of batter-seasons) and reduces power for everyone else; results are not checked at another K.
- The parametric p assumes the log reference distances are normal; it is slightly conservative on pseudo-selves. The capped Cauchy combination is slightly liberal at α = 0.05 (up to 5.8%) but accurate at the small p-values where BH decisions are made.
- Consecutive pairs share a season, and the same batter enters up to four pairs and four overlapping groups; the procedures above are designed to stay valid under this dependence, but the population shares (e.g. 27% of cells with p < 0.05) are descriptive, not independent counts.
- League SD scaling weights 1 SD of EV equal to 1 SD of LA; a different weighting would change distances.
- The split-half baseline exists only for batter-season-groups with ≥ 200 balls (9 cells in G1), so it describes high-volume batters.
- Reference batters for the self-vs-others test share the batter's side but differ in other ways (power, speed); the test does not adjust for player type.

## Outputs

| File | Content |
| --- | --- |
| `outputs/zone_groups/tables/zone_group_self_vs_others.csv` | Per cell: n, d_self, reference distances, rank and parametric p (raw, overlap-adjusted), per-pair q |
| `outputs/zone_groups/tables/zone_group_change_test.csv` | Per cell: observed W2D, null mean and 95th percentile, raw and adjusted p, per-pair q |
| `outputs/zone_groups/tables/zone_group_combined.csv` | Per batter-side × group and test: pairs, combined p, q, verdict |
| `outputs/zone_groups/tables/zone_group_split_half_noise.csv`, `zone_group_league_shift.csv` | Baselines (a) and (c) |
| `outputs/zone_groups/tables/zone_group_summary.csv` | The per-group summary above |
| `outputs/zone_groups/figures/zone_group_w2d_distributions.png` | d_self, split-half noise, and other-batter distances by group |
| `outputs/zone_groups/figures/zone_group_pvalues.png` | Raw p-value histograms for both tests |
