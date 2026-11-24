# Simulation design and analysis decisions

**Project:** When do cluster-robust intervals fail together, and can a panel tell before it happens?  
**Status:** Proposed design; full simulation sweep not yet run.

## 1. Research question

This simulation studies when several inference procedures can simultaneously produce confidence intervals with poor coverage under non-Gaussian cluster effects, and whether observable panel-shape statistics can identify panels in which inference is unreliable.

The design separates two features of the cluster effects:

1. **Shape:** population skewness of the cluster-effect distribution.
2. **Magnitude:** standard deviation of the cluster effects relative to the noise in an equally weighted cluster mean.

This separation matters because changing the parameter of an unstandardised log-normal draw also changes its scale. Cluster-effect draws will therefore be standardised before their target magnitude is applied.

## 2. Data-generating process

The baseline panel has:

- \(C\) clusters;
- \(M=12\) periods;
- 12 observations per cluster;
- true treatment effect equal to zero;
- no common-date shock;
- observation-level (per-row) weights.

The no-common-date-shock choice follows the skewness rows in the reference design. Weights are drawn per observation, matching the repository's `cluster_weights=False` setting. The weight parameter is the log-scale standard deviation used to generate log-normal weights; it is not itself the population skewness of the weights.

The zero-skewness cluster-effect condition is the Gaussian control.

## 3. Cluster-effect distribution and skewness axis

For positive target skewness, cluster effects begin as centred log-normal draws. If \(Z\sim N(0,1)\), define

\[
X=\exp(\sigma Z)-\exp(\sigma^2/2).
\]

The population skewness of this centred log-normal variable is

\[
\gamma_1(\sigma)
=
\left(\exp(\sigma^2)+2\right)
\sqrt{\exp(\sigma^2)-1}.
\]

The value of \(\sigma\) is solved numerically for each target population skewness.

| Target population skewness | Log-normal \(\sigma\) |
|---:|---:|
| 0 (Gaussian control) | Gaussian draw |
| 0.5 | 0.164055 |
| 1 | 0.314264 |
| 2 | 0.551384 |
| 4 | 0.832555 |

For each non-Gaussian target, the centred log-normal draw is **standardised to unit variance** before it is multiplied by the target cluster-effect standard deviation. This ensures that changing skewness changes distributional shape, not the intended effect-size scale.

For skewness zero, use standard normal cluster effects, also with unit variance before scaling.

## 4. Cluster-effect magnitude axis

Define the effect-size ratio

\[
\rho
=
\frac{\operatorname{SD}(\text{cluster effects})}
{\operatorname{SD}(\text{noise in an equally weighted mean of 12 rows})}.
\]

Set the row-noise standard deviation to one. Under independent unit-variance row noise, the standard deviation of an equally weighted mean of 12 rows is

\[
\frac{1}{\sqrt{12}}.
\]

Thus the target standard deviation of the cluster effects is

\[
\operatorname{SD}(\text{cluster effects})
=\frac{\rho}{\sqrt{12}}.
\]

Use four magnitude levels:

\[
\rho\in\{0.5,\;1,\;2,\;4\}.
\]

**Implementation rule:** generate a unit-variance cluster-effect draw with the required shape, then multiply it by \(\rho/\sqrt{12}\). Do not multiply the unstandardised centred log-normal draw directly by this value.

## 5. Main simulation grid

The main grid crosses:

- 5 population-skewness levels: \(0, 0.5, 1, 2, 4\);
- 4 effect-size ratios: \(0.5, 1, 2, 4\);
- 7 cluster counts: \(5, 8, 11, 13, 20, 30, 50\).

This gives \(5\times4\times7=140\) main-grid cells.

A supplementary 12-cell weight-robustness sweep is planned at the repository's log-normal weight parameter 3.5. These cells are additional to the 140-cell main grid. The exact combinations in the supplementary sweep will be recorded in the run configuration before execution. The weight parameter is held at its baseline value in the main grid.

## 6. Monte Carlo settings

- Monte Carlo replications per cell: 600.
- Base seed: 20.
- Cell-specific seed: base seed plus a deterministic cell index, recorded with the output.
- Bootstrap replications for bootstrap-based intervals: 400.
- Wild-cluster test: exact sign enumeration for \(C\leq24\); 4,000 random sign vectors for \(C=30\) and \(C=50\).

The full sweep will not be started until the design and implementation checks are complete.

## 7. Inference procedures and reporting

The procedures compared are:

1. Percentile bootstrap interval.
2. Conventional cluster-robust \(t\)-interval.
3. Two-way procedure.
4. Wild-cluster test.

Coverage/rejection rates are calculated against the true effect of zero. Report the Monte Carlo standard error alongside each estimated rate.

### Two-way procedure

The primary two-way result uses the note's wider-standard-error procedure: use the wider applicable standard error, including the prescribed fallback when the two-way variance estimate is non-positive or unavailable.

The denominator is the number of replications in which the procedure returns a verdict (`verdict_is_available`). The flag `verdict_is_two_way` records whether the two-way/wider standard error was selected; it is **not** an availability flag and must not be used to determine the denominator.

As a secondary result, report the plain Cameron–Gelbach–Miller interval with the abstention rule. Report its usable replication count and denominator separately.

For every procedure, retain the number of replications returning a verdict and the number of rejections/coverage successes among those verdicts. Report availability separately rather than silently treating abstentions as non-rejections.

### Wild-cluster test at five clusters

With five clusters, exact sign enumeration has only \(2^5=32\) sign patterns. For a two-sided test, the smallest attainable p-value is \(2/32=0.0625\). It therefore cannot reject at the 5% level. Mark this result **“cannot reject by construction”**; do not plot it as a zero rejection rate or interpret it as evidence of correct size.

The wild-test calculation supports exact enumeration through 24 clusters and random sign draws above that. The simulation-sweep code must not impose a lower cluster-count cutoff that skips \(C=20,30,50\).

## 8. Implementation requirements before the full sweep

The simulation code must satisfy all of the following:

1. **Correct effect standardisation.** Centre and standardise each log-normal cluster-effect draw to unit variance before multiplying by \(\rho/\sqrt{12}\). The Gaussian control must have the same target standard deviation.
2. **Correct period count.** Pass \(M=12\) explicitly; do not rely on the repository function's default period count.
3. **Correct panel size.** Use 12 observations per cluster.
4. **Wild-test coverage.** Run the wild test at all cluster counts. Use exact enumeration through \(C=24\) and 4,000 random sign vectors at \(C=30,50\).
5. **Correct two-way denominator.** Use `verdict_is_available` to determine whether a verdict was returned. Never use `verdict_is_two_way` as a proxy for availability.
6. **Availability reporting.** Save the usable count and availability fraction for each estimator separately, in addition to its conditional rejection/coverage rate.
7. **Reproducibility.** Save parameter values, seed, replication count, estimator settings, and usable denominators with each cell's output.

The repository's two-way inference implementation already contains the wider-standard-error approach. The key required changes are to the simulation generator and sweep orchestration, including effect standardisation, period count, wild-test cutoff, and availability reporting.

## 9. Shape statistics for the panel diagnostic

The diagnostic stage will evaluate three panel-shape statistics:

1. Sample skewness of the cluster means.
2. Largest absolute cluster mean divided by the median absolute cluster mean.
3. Share of total weight assigned to clusters whose means lie on the heavy side of the median.

The third statistic will be finalised after clarifying the definition of “months on median side” in Table 2 of the reference note. The reported Hyperliquid value of 72.7% across 11 months does not appear to be a simple count above or below the ordinary sample median. The statistic should not be presented as an exact replication of the note until this definition is resolved.

## 10. Threshold calibration

Calibrate diagnostic thresholds separately by cluster count, using the Gaussian-control panels to target a 5% false-withhold rate.

The threshold-calibration procedure and resulting thresholds will be saved and reported. Whether calibration should pool across the four \(\rho\) levels or use separate thresholds by \(\rho\) remains open for discussion before the diagnostic analysis is locked.

## 11. Reporting and interpretation

For each cell, report:

- target population skewness and corresponding log-normal \(\sigma\), where applicable;
- target effect-size ratio \(\rho\) and resulting cluster-effect standard deviation;
- cluster count, period count, observations per cluster, and weight-generation setting;
- Monte Carlo estimate and Monte Carlo standard error for each inference procedure;
- usable replication count and availability fraction for each procedure;
- number of rejections/coverage successes and the denominator used.

Do not interpret a low rejection rate when a procedure rarely returns a verdict as evidence of good size. Keep conditional performance and verdict availability visible in tables and figures.

All design choices, code changes, and output files will be retained so that the sweep can be reproduced.

---

# Amendment 1, 20 November 2026 (written before any full sweep has run)

Reason: Daniel Gatto's reply of 20 November 2026 ran my design at several corners (13 clusters, 12 rows per cluster, 12 dates, weight parameter 1.0, 600 replications, seed 20). The top of my original grid (skewness 4, ratio 4) stays under 10% for the t interval at every cluster count he tried (8, 11, 13, 20, 30, 50; the highest is 0.097 at 8 clusters), so no cell in my original grid would be a joint-failure cell and Part 2 would have nothing to detect. His runs also show that joint failure begins between skewness 4 and 11, and that the note's 0.42 cell corresponds to a ratio of about 94 in my units (0.5 x 54.1 x sqrt(12) = 93.7). I am therefore extending both axes upward and keeping my original low points.

This amendment replaces sections 3 (levels), 4 (levels), 5, 9 and 10 where they conflict with it. Everything else stands.

## A1. Skewness axis

Levels: target skewness 0, 0.5, 1, 2, 4, 6, 8, 11.16 and 414.36.

| Target | Log-normal sigma |
|---:|---:|
| 0 (Gaussian control) | Gaussian draw |
| 0.5 | 0.164055 |
| 1 | 0.314264 |
| 2 | 0.551384 |
| 4 | 0.832555 |
| 6 | 0.988859 |
| 8 | 1.091055 |
| 11.16 | 1.2 |
| 414.36 | 2.0 |

The top two levels are specified by sigma (1.2 and 2.0), as in the note, so their skewness values are the formula's outputs. Levels 6 and 8 locate the boundary between 4 and 11 instead of only bracketing it. Standardisation to unit variance and the Gaussian control for skewness 0 are unchanged.

## A2. Effect-size axis

Levels of rho: 0.5, 1, 2, 4, 16, 94. The definition is unchanged, so the SD of the cluster effects is rho / sqrt(12) with unit row noise, which gives 0.1443, 0.2887, 0.5774, 1.1547, 4.6188 and 27.1355. Rho = 94 matches the note's 0.42 cell. Daniel's runs show that at skewness 4 and 11 the rates rise with rho up to about 16 and change little afterwards, while at skewness 414 they keep climbing, so 16 and 94 are both needed.

## A3. Main grid and workload

- 9 skewness levels x 6 rho levels x 7 cluster counts (5, 8, 11, 13, 20, 30, 50) = 378 cells at weight parameter 1.0.
- Weight-robustness sweep at weight parameter 3.5: 12 cells, additional to the main grid. The exact combinations will be recorded in the run configuration before execution, with skewness 11.16 and 414.36, rho 16 and 94 and cluster counts 8, 13 and 20 as the default choice.
- Workload estimate: Daniel timed a 13-cluster cell at about 9 seconds and the exact wild test at 20 clusters at about 0.2 seconds per replication, about 2 minutes per cell. My rough estimate is about 3 hours for the main grid. I will time one cell at each cluster count before the full run and record the timings.

## A4. Wild test cutoff

The repository's interval_coverage.py has WILD_MAX_CLUSTERS = 13. The sweep must not use that cutoff. It runs the wild test at all cluster counts: exact enumeration up to 24 clusters and 4,000 random sign vectors at 30 and 50.

## A5. Shape statistics (replaces section 9)

Following Daniel's reply, the "months on median side" statistic in his calibration script (shape() in wild_test_calibration.py) centres the clusters on their unweighted mean and counts the share of clusters on the same side of the mean as the median. For Hyperliquid that is 8 of 11. His note's wording "on one side of their median" was loose, and the script's docstring is the correct definition. I will report four statistics, each under its own name:

1. Sample skewness of the cluster means.
2. Largest absolute cluster mean divided by the median absolute cluster mean.
3. Median-side share: the share of clusters on the same side of the unweighted mean as the median (the script's definition).
4. Heavy-side weight share: the share of total weight in clusters whose means lie on the heavy side of the median (my original statistic, kept as an extra).

All four are fixed before the sweep. Because four candidates are compared, the write-up will say so, and the detection results will be read with that in mind. The sample skewness of C cluster means cannot exceed (C - 2) / sqrt(C - 1) (3.17 at 13 clusters), so it cannot track population skewness at the high end.

## A6. Calibration (replaces section 10)

Thresholds are set separately for each cluster count on the Gaussian control panels (skewness 0), targeting a 5% false-withhold rate, and pooled across the six rho levels. The reasons are that all four statistics are scale-free (under Gaussian effects the cluster means stay Gaussian whatever the ratio) and that a real panel does not reveal its ratio, so a threshold that depends on it could not be applied. Before pooling, I will compare the 95th percentiles of each statistic across the rho levels at each cluster count. If they differ materially, I will record that and the change here before analysis.

Thresholds are set on a separate block of control replications (seed 10000 + replication index), and false-withhold rates are measured on fresh Gaussian panels.

## A7. Unchanged

Two-way counting (the note's procedure as primary, plain CGM as secondary, counted over verdict_is_available), the wild test at 5 clusters ("cannot reject by construction"), reporting requirements, 600 replications, base seed 20 and 400 bootstrap replications.
