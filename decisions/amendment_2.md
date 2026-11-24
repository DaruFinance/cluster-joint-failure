# Amendment 2, 24 November 2026 (written before any sweep has run)

Project: When do cluster-robust intervals fail together, and can a panel tell before it happens?
Base documents: the spec of 21 Sep 2026 (`original_spec/spec.txt`) and Abisa Rajasekar's `decisions_v2.md` with Amendment 1 (20 Nov 2026). Abisa stepped back on 20 Nov; Daniel Gatto finishes the work. This amendment replaces anything in those documents it conflicts with and leaves the rest standing. Every decision below is fixed before any cell of the sweep has been run; the file's SHA-256 is recorded in `decisions/HASHES.md` and committed before the sweep script runs.

Reasons for the changes are in `checks/step0_abisa_review.md`.

## B1. Code base and gate
- Estimators and panel generator are imported unchanged from `crypto-adverse-selection` at commit `64334eabc9ce9418a0146a667e9ec4a11b54c042`: `panel`, `assert_crossed` (reproduce/analysis/interval_coverage.py), `cluster_bootstrap`, `two_way_se`, `wild_cluster_p`, `effective_clusters`, `t_crit_95` (makercex/inference.py). The repo's `size()` and its `WILD_MAX_CLUSTERS = 13` cutoff are not used.
- Gate (spec): the note's Table 1 must be reproduced to two digits before anything is changed. Table 1 is the file `reproduce/coverage_sweep.json` at commit `7050557` (26 Aug 2026). Result of the gate (run 24 Nov, before this amendment was hashed): PASSED, all 95 entries of Table 1 reproduce exactly from commit 7050557, and HEAD's shipped file rebuilds byte-identically; HEAD differs from Table 1 only in the two-way rate at weight skew 2.5 and 3.5, from the 15 Sep abstention-guard fix. Details in `checks/step1_table1/`.
- Code fence (24 Nov): the project's cell code, run with the repo's own seeding, reproduces all 18 cells of Daniel's 20 Nov grid check exactly (`checks/step3_fence/`).

## B2. Data-generating process
- C clusters x M = 12 dates, 12 rows per cluster (one per date), crossed design asserted on every cell; true effect zero; no common-date shock (the note's skew rows have none).
- Weights per row, `exp(weight_skew * N(0,1))` (the repo's `cluster_weights=False`, its "easy case"), independent of values.
- Panel size differs from the note's Table 1 (40 rows per cluster, 10 dates): here 12 rows x 12 dates, as Abisa decided. Fewer rows per cluster lowers the Kish count under weight skew, so abstention fires more often than in the note.
- Cluster effects: unit-variance shape draw times `rho / sqrt(12)`, row noise N(0,1). Standardisation divides by the population SD constant of the shape distribution, never by the sample SD of the C draws. rho is nominal: it is defined against the noise of an equally weighted mean of 12 rows; with row weights the noise in a weighted cluster mean is larger (about sqrt(e) = 1.65 times at weight skew 1.0). Through the repo's `panel()`, which draws `(lognormal(0, sigma) - exp(sigma^2/2)) * cluster_effect`, this is `cluster_effect = rho / sqrt(12) / sd(sigma)` with `sd(sigma) = sqrt((exp(sigma^2) - 1) exp(sigma^2))`; for the Gaussian control `cluster_effect = rho / sqrt(12)`.

## B3. Grid (474 cells)
- **Main grid, 378 cells** (Amendment 1, unchanged): skewness {0, 0.5, 1, 2, 4, 6, 8, 11.16, 414.36} (sigma per A1) x rho {0.5, 1, 2, 4, 16, 94} x C {5, 8, 11, 13, 20, 30, 50}, weight skew 1.0.
- **Weight block, 96 cells** (widens Amendment 1's 12, which are a subset): weight skew {1.5, 2.5, 3.5} x skewness {0, 4, 11.16, 414.36} x rho {16, 94} x C {8, 13, 20, 50}. This restores the spec's weight-skew levels on the part of the grid where failure happens, plus Gaussian controls so false-withhold rates can be measured under weight skew.

## B4. Monte Carlo
- Replications: 600 per cell in the main grid. In the weight block, where the abstention rule thins the verdicts, 600 at weight skew 1.5, 1,800 at 2.5 and 3,600 at 3.5 (checker's estimate of P(Kish >= 5) at 3.5: 0.06 / 0.20 / 0.35 at C = 8 / 13 / 20). Cells that still return few verdicts are reported with their counts and Wilson intervals, not dropped.
- 400 bootstrap draws for the percentile interval (as the repo's sweep).
- Seeds: each replication's generator is `numpy.random.default_rng(SeedSequence([20, cell_id, rep]))`, where `cell_id` is the cell's fixed position in `results/grid.json` (written before the run). The panel is drawn first; then one integer `boot_seed = rng.integers(2**31)` seeds both `cluster_bootstrap` calls and `wild_cluster_p`. Cells therefore use independent streams (this fixes the overlap in Abisa's section 6).
- Wild test: exact enumeration of all 2^C sign vectors for C <= 24 (the library's rule), 4,096 random sign vectors at C = 30 and 50 (spec's number), p = (1 + hits) / (1 + 4096) there.

## B5. Estimators and counting (per replication)
1. **Percentile**: one-way `cluster_bootstrap(values, weights, clusters, n_boot=400)`; verdict = `verdict_is_available`; reject = `clears_zero_percentile`; width from `ci95`.
2. **t**: same call; reject = `clears_zero`; width from `ci95_t`.
3. **Two-way (primary)**: `cluster_bootstrap(..., cluster_b=dates)`, the repo's wider-SE procedure; verdict = `verdict_is_available` (never `verdict_is_two_way`); reject = `clears_zero`; width from the interval the verdict reads (`ci95_t_two_way` if `verdict_is_two_way`, else `ci95_t`).
4. **Plain CGM (secondary)**: `two_way_se(...)`; verdict when the two-way variance is positive and min(Kish count on clusters, Kish count on dates) >= 5; t critical value on df = floor(that minimum) - 1; reject when |point| > t * se.
5. **Wild (sign-flip)**: `wild_cluster_p(values, weights, clusters)`; verdict = finite p; reject = p < 0.05. Ungated, as in the note's Table 1. Secondary: the same test gated by the abstention rule (one-way Kish count >= 5).
- At C = 5 the exact test's smallest p is 2/32 = 0.0625: such cells carry the flag `wild_cannot_reject_by_construction` and are never plotted as a zero rate.

## B6. Outputs per cell and estimator
n_verdict, n_reject, rejection rate among verdicts with MC SE sqrt(p(1-p)/n_verdict) and a Wilson 95% interval (the binomial SE is zero at a rate of zero), verdict rate n_verdict/600, unconditional rate n_reject/600, mean interval width over verdicts. Plus parameters, cell_id, seeds rule, code and repo SHAs, runtime. One row per cell in `results/cells.csv` and `results/cells.json`; per-replication flags and shape statistics in `results/reps/cell_<id>.npz`.

## B7. Joint failure (the definition Part 2 is measured on)
- **Primary**: a cell fails jointly when all four estimators (percentile, t, two-way primary, wild ungated) return a verdict on at least half the replications and each has a rejection rate among its own verdicts above **0.10** (twice nominal; Abisa's 28 Sep definition, also used in Daniel's 20 Nov check). Point estimates.
- **Secondary, reported whatever they show**: cutoffs 0.15 and 0.20, and a strict version requiring each estimator's rate minus 1.96 MC SE to exceed 0.10.
- Rates are conditional on verdicts for percentile, t and two-way and unconditional for the wild test, which has no abstention gate. Detection (B9) is measured on all replications of a failing cell, whether or not a verdict was returned.
- C = 5 cells cannot qualify (no verdicts for three estimators; wild cannot reject). Stated, not hidden.

## B8. Shape statistics (fixed; computed from the panel alone)
Inputs per panel: cluster means m_c (fill-weighted mean of the cluster's rows, as `cluster_bootstrap` computes them) and cluster weight totals W_c. Let d_c = m_c - mean(m), mean unweighted.
- **S1 |skewness|**: |mean(d^3) / sd(d)^3| with sd at ddof = 1 (the repo's `shape()` formula), absolute value so the rule is direction-free. The signed value is also stored. With ddof = 1 its maximum over C points is (C-2)(C-1)/C^1.5 (1.07 at C = 5, 2.82 at C = 13), so it cannot track population skewness at the high end.
- **S2 max/median ratio**: max|d_c| / median|d_c| (deviations from the unweighted mean of cluster means, so the statistic does not depend on where the effect sits).
- **S3 median-side share**: share of clusters with sign(d_c) = sign(median(d)) (the repo's `shape()` definition, Amendment 1 A5).
- **S4 heavy-side weight share**: heavy side = above the median of m if mean(m) >= median(m), else below; S4 = sum of W_c over clusters strictly on the heavy side / sum of W_c.
- Prediction recorded now: in this design weights are drawn independently of effects, so S4 should sit near the share of clusters on that side whatever the skew and is expected to have little or no power.
- Four candidates are compared, and the results are read with that in mind.

## B9. Calibration and evaluation
- **Calibration block**: Gaussian-control panels (skewness 0), weight skew 1.0, for every C and every rho, 600 per (C, rho), generator `SeedSequence([10000, C, rho_index, rep])`. Panels only; no estimators.
- **Threshold** per statistic and C, pooled over rho: the smallest calibration value v with share(stat > v) <= 0.05. Withhold when stat > v. Discreteness (S3) means the achieved rate can be below 0.05; it is reported.
- The statistics are only approximately scale-free here: with row weights the cluster-mean noise is a scale mixture, so the null distribution moves a little with rho (the checker saw the C = 13 q95 of S2 go from 5.86 to 5.46 across rho). The pooling check measures it.
- **Pooling check** (Amendment 1 A6): for each C and statistic, the false-withhold rate of the pooled threshold within each rho's calibration panels. Material = outside 0.05 +/- 0.02. Pooling is kept either way, because a panel does not reveal its rho; any material difference is reported.
- **False-withhold rate**: measured on the main grid's skewness-0 cells (fresh panels, not the calibration block), per C and pooled. Also on the weight block's skewness-0 cells with the weight-1.0 thresholds (transport check).
- **Detection rate**: share of replications withheld, in each jointly failing cell; reported by skewness level (pooled over failing cells at that level), by C and overall, with MC SE from independent cells: sqrt(sum p_i(1-p_i)/n_i) / k.
- **Headline criterion** (spec): a candidate is stated as a result if, under the primary failure definition, overall detection >= 0.80 and measured false-withhold < 0.10. Otherwise the negative result is stated plainly.
- **Secondary**: in each failing cell, the t interval's rejection rate among the replications the rule lets through.

## B10. Figure
One figure: rejection rate against C (log axis), one panel per estimator (percentile, t, two-way, wild), one line per skewness level, at rho = 94 (the note's 0.42 cell) and weight skew 1.0; error bars +/- 1.96 MC SE; dashed line 0.05, dotted line 0.10. C = 5: percentile, t and two-way not plotted (no verdicts, annotated); wild marked "cannot reject by construction". The same figure for every other rho goes in `figures/supplement/`.

## B11. Run
One cell per C timed before the full run (recorded). Full run as worker processes with one BLAS thread each, at most 12 at once. Results are written once; a rerun goes to a new folder.

## B12. Scope
This work stops at results, figure, tables and code. The 4-6 page note is written separately.
