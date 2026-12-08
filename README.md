# When do cluster-robust intervals fail together, and can a panel tell before it happens?

Reproducibility package for the paper "When Cluster-Robust Intervals Fail Together" by Daniel Gatto and Abisa Rajasekar: code, results, decision record and checks. The paper is on SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7797860

## How it was run
- Estimators and panel generator: `crypto-adverse-selection` (https://github.com/DaruFinance/crypto-adverse-selection) at commit `64334ea`, imported unchanged and hash-checked on import (`src/pinned_files.json`).
- Gate: the note's Table 1 reproduces exactly (all 95 entries) from commit `7050557`, and HEAD's shipped sweep rebuilds byte-identically (`checks/step1_table1/`).
- Decisions: the design in `decisions/decisions_v2_abisa.md` (with Amendment 1), then `decisions/amendment_2.md` and `decisions/amendment_2a.md`, both hashed and committed before any sweep cell ran (`decisions/HASHES.md`, git log). One deviation, which cannot change any number, is in `decisions/DEVIATIONS.md`. Commit ids recorded in result files predate a history cleanup on 7 Dec 2026; `decisions/COMMIT_MAP.md` maps them to the current ids.
- Grid: 474 cells. The main grid is 9 skewness levels {0, 0.5, 1, 2, 4, 6, 8, 11.16, 414.36} x 6 effect-size ratios rho {0.5, 1, 2, 4, 16, 94} x 7 cluster counts {5, 8, 11, 13, 20, 30, 50}, at weight skew 1.0 with 600 replications per cell. A weight block adds 96 cells: weight skew {1.5, 2.5, 3.5} x skewness {0, 4, 11.16, 414.36} x rho {16, 94} x C {8, 13, 20, 50}, at 600 / 1,800 / 3,600 replications. Panels are 12 dates x 12 rows per cluster, true effect zero, no date shock, row-level lognormal weights. rho = SD of cluster effects / (1/sqrt 12), a nominal ratio.
- Joint failure (fixed before the run): percentile, t, two-way and wild each return a verdict on at least half the panels, and each rejects a true null more than 10% of the time among its verdicts.

## Reproduce
```
python src/sweep.py grid                   # writes results/grid.json (already committed)
python src/sweep.py run --workers 28       # ~1.5 h of wall time at 12-28 workers on this PC; C=20 dominates (exact 2^20 sign enumeration, ~1 s per replication)
python src/sweep.py calibrate --workers 12
python src/sweep.py gather
python src/analyse.py                      # Part 2 tables
python src/figures.py                      # size maps
python src/exploratory_influence.py       # Amendment 3
python src/amendment4.py t2               # Amendment 4: mechanism test (seconds)
python src/amendment4.py t3 --workers 24  # Amendment 4: six alternative methods (~1 min)
python src/amendment4.py t5 --workers 24  # Amendment 4: regression slope (~1.5 min)
python src/precision.py --workers 24      # 2,400-replication extension (~2.3 CPU-hours)
python src/anchor.py                      # real-panel anchor
python src/amendment5.py x1 --workers 24  # Amendment 5: weighted Johnson, stricter power bars
python src/amendment5.py x2               # Amendment 5: slope split by treated tail draws
python src/amendment5.py x3               # Amendment 5: fill-count subsets (~2 min)
python src/amendment6.py                  # Amendment 6: returns-panel subsets (~5 min)
python src/amendment7.py                  # Amendment 7: cluster jackknife (CR3) (~20 s)
python src/amendment8.py run --workers 16  # Amendment 8: three recent procedures (~10 min on 16 cores)
python src/amendment8.py report
python src/amendment9.py --workers 16     # Amendment 9: score bootstrap on the real-panel subsets (~1 min)
python checks/csb_reproduction.py         # our cluster score bootstrap against Chiang, Sasaki and Wang's Figure 2
python checks/gu_reproduction.py          # our Gafarov-Ura critical value against their Design 2 tables
python note/make_note_assets.py && python note/make_a4_assets.py && python note/make_a5_assets.py && python note/make_figs.py
```
Every replication is seeded with `SeedSequence([20, cell_id, rep])` and every calibration panel with `SeedSequence([10000, C, rho_index, rep])`, so the results do not depend on the worker count. The path to a checkout of `crypto-adverse-selection` is set by the `CAS_REPO` environment variable.

## Files
| path | what |
|---|---|
| `results/cells.csv`, `results/cells.json` | one row per cell. Per estimator (percentile, t, two_way, cgm, wild, wild_gated): verdicts, rejections, rejection rate, MC SE, Wilson 95% bounds, verdict rate, unconditional rate, mean interval width. Also parameters, seed rule, code and repo SHAs, seconds |
| `results/cells/cell_<id>.json` | the per-cell summaries that cells.json gathers |
| `results/reps/cell_<id>.npz` | per replication: every estimator's verdict and rejection flags and widths, point estimate, Kish counts, wild p, S1-S4, raw cluster means and weights |
| `results/calibration.npz` (+ `_meta.json`) | 42 blocks (C x rho) of 600 Gaussian-control panels: signed skew, S1-S4 |
| `results/thresholds.json` | per-C thresholds, calibration withhold, pooling check (43 material entries) |
| `results/shape_table.{md,csv,json}`, `results/failing_cells.json` | Part 2 table, sensitivity to the failure definition, per-cell detection |
| `figures/size_map_rho94.{pdf,png}` | the size map (rho 94 = same cluster-effect SD as the note's 0.42 cell) |
| `figures/supplement/` | the same map at every other rho, and the weight block |
| `checks/` | Table 1 reproduction gate; code fence; timing; mechanism check; run logs |

## Results

### Part 1: size map (main grid, weight skew 1.0)
- **Gaussian control:** t and wild sit within 3 MC SE of 0.05 at every C >= 8; so does two-way, with one exception (0.025 at C = 30, rho 0.5, 15 of 600). The percentile bootstrap over-rejects even here (0.045-0.134, worst at C <= 13), as in the note.
- **Joint failure needs both shape and scale.** No cell with skewness <= 2 fails. On the main grid, failing cells appear only at rho 4 (9 cells), 16 (26) and 94 (28); with the weight block, 9 / 40 / 45. At rho <= 2 the cluster effects are too small against the row noise to matter, whatever their shape.
- **At rho 94** the t interval at C = 8 rejects 0.053 (skewness 0), 0.142 (4), 0.200 (11.16) and 0.445 (414.36). At skewness 414.36 all four methods sit at 0.31-0.48 for every C from 8 to 50 (t 0.338 at C = 50). Adding clusters does not cure the most skewed case. At skewness 4 the rates fall to about 0.09-0.10 at C = 50 (about 0.12 at C = 20).
- **The four methods fail together, by about the same amount.** The wild sign-flip test is not a safe harbour: it tracks the t interval closely, with a highest rate of 0.43.
- **Two-way equals t almost everywhere** (largest gap 0.028), because this design has no date shock. Plain CGM is at most 0.05 from two-way and returns a verdict on at least 96.8% of panels (main grid, C >= 8; far fewer in the weight block, down to 3.8%).
- **C = 5:** percentile, t, two-way and CGM never return a verdict. Kish <= C, with equality only for equal cluster weights, so with continuous weights the Kish count is below 5 with probability 1 (largest observed 4.9997). The wild test cannot reject by construction (smallest p = 2/32). So no C = 5 cell can fail, and none can be detected.
- **Weight block:** the 31 failing weight-block cells split 21 at weight skew 1.5, 10 at 2.5 (C = 20 and 50) and 0 at 3.5. At 3.5 the abstention rule withholds most verdicts (t verdict rate 0.06 / 0.21 / 0.34 at C = 8 / 13 / 20; at C = 50 t returns 0.55 but two-way only 0.37-0.39), so no 3.5 cell can qualify under the 50% verdict rule; at 2.5 the same happens at C = 8. That is "cannot be scored", not "no failure": among the verdicts that are returned, rates stay high (t 0.38 at C = 50, skewness 414.36, weight skew 3.5). In Gaussian controls at weight skew 1.5-3.5, t / two-way / CGM run up to about 0.09 among verdicts (means 0.065 / 0.058 / 0.061), while wild stays at 0.043-0.067.
- **Primary failure definition:** 94 failing cells (63 main, 31 weight block). At cutoffs of 0.15 and 0.20: 51 and 24 cells. Under the strict version (rate - 1.96 SE > 0.10): 61.

### Part 2: shape statistics (thresholds per C for a 5% false-withhold on Gaussian controls, pooled over rho)

| candidate | false-withhold (main) | detection, 94 failing cells | skew 4 | 6 | 8 | 11.16 | 414.36 | meets 0.80 / 0.10 bar |
|---|---|---|---|---|---|---|---|---|
| S1 \|sample skewness\| | 0.047 | 0.714 (SE 0.002) | 0.580 | 0.677 | 0.709 | 0.754 | 0.765 | no |
| S2 max/median abs deviation | 0.051 | 0.482 | 0.279 | 0.377 | 0.437 | 0.510 | 0.645 | no |
| S3 median-side share | 0.015 | 0.475 | 0.263 | 0.420 | 0.475 | 0.517 | 0.577 | no |
| S4 heavy-side weight share | 0.051 | 0.119 | 0.144 | 0.044 | 0.047 | 0.138 | 0.165 | no |

- **Headline: negative.** No candidate reaches 80% detection at under 10% false-withhold. The best, S1, catches 71%. This holds under every failure definition (S1 0.714-0.743; S2 at most 0.603, at the 0.20 cutoff with 24 cells).
- **By cluster count, S1 detects 0.38 / 0.55 / 0.63 / 0.84 / 0.93 / 0.98 at C = 8 / 11 / 13 / 20 / 30 / 50.** It clears 0.80 only from C = 20 up. This was not the pre-registered bar, so it is a breakdown, not the result. Across C, detection is weakest where the failure is worst (C = 8); across skewness it is the reverse (highest at 414.36). S2 and S3 approach 0.9 only at C = 50.
- **Main grid only:** S1 detection is 0.695 (63 cells). The headline uses all 94 failing cells, as fixed in `src/analyse.py` before the results existed.
- **The rule withholds the wrong panels (exploratory, not pre-registered; `checks/step5_mechanism.txt`).** Pooled over the failing cells, the t interval rejects on 16.2% of the panels S1 withholds (7,756 of 47,809) and 30.0% of those it lets through (4,970 of 16,573); S2 and S3 show the same direction (withheld 0.159 / 0.149, let through 0.239 / 0.249). 99.2% of the false rejections have a negative point estimate. The likely reading, not measured directly: under right-skewed effects a false rejection happens on a panel that drew none of the rare large clusters, which looks symmetric, while the panels that look skewed carry a large cluster and a wide interval. In this design, withholding on shape leaves the remaining verdicts less reliable, not more. This is the main exploratory finding of Part 2. (The pre-specified Amendment 2 output is the per-cell rate among panels let through; its unweighted mean over the 94 cells is 0.392 against 0.195 before screening. The pooled 0.300 weights panels, not cells; the note reports both.)
- **S4 behaves as predicted before the run:** with weights independent of effects it has no power (0.049 on the main grid, equal to its false-withhold rate). It also fails the transport check, with false-withhold of 0.20 / 0.36 / 0.42 at weight skew 1.5 / 2.5 / 3.5. S1-S3 transport cleanly (0.044 / 0.048 / 0.012 under weight skew).
- **S3 is discrete,** so its 5% target cannot be met. Its achieved calibration rates are 0 to 0.037, it never withholds at C = 5, and its 0.015 false-withhold reflects that discreteness rather than good calibration.
- **Pooling across rho is approximate:** 43 (C, statistic, rho) entries fall outside 0.05 +/- 0.02: 34 from S3 (mostly its discreteness), 4 S1, 3 S4, 2 S2. At large C the S1 and S2 thresholds over-withhold at rho 0.5 (0.083 and 0.092 at C = 50) and under-withhold at rho 94 (0.025 and 0.027 at C = 50; near nominal at C = 20 and 30). Since failing cells sit at high rho, false-withhold there runs at or below nominal.
- **Four candidates were compared,** so the best one's numbers carry a selection effect. It is small here, because the bar is missed anyway.

### Amendment 4 (4 Dec 2026; locked, pushed to GitHub and OpenTimestamped before any of its code ran)
Spec `decisions/amendment_4.md`, proof `decisions/timestamps/`, code `src/amendment4.py`, results `results/amendment4/`.
- **T2, mechanism (all three predictions hold).** In the 94 failing cells, panels with no cluster draw above sigma are 24% of panels but carry 64% of the t interval's false rejections: t rejects 53.6% of them against 9.4% of tail-draw panels (higher in 68 of 68 eligible cells). S1 withholds 82.7% of tail-draw panels against 48.4% of no-draw panels (66 of 68 cells), and 84.6% of withheld panels are tail draws. The one-sided 5% test of a positive mean has size 0.007 (max cell 0.025).
- **T3, repairs (both predictions hold).** Repair = null rate <= 0.10 and mean power >= 0.50 at +/-3 SD. Johnson's skewness-adjusted t repairs 52 of 70 failing cells at skewness 4-11.16 and 4 of 24 at 414.36; percentile-t 35 and 0; Mammen wild 22 and 0; CR1 (G-1), CR2 + Bell-McCaffrey and Webb wild none. Johnson's power is 0.996 for effects in the tail direction but 0.523 in the other. A tie bug in the bootstrap p-value (rounding decided exact ties at C <= 8) was found by the checker and fixed with the library's 1e-9 slack; no verdict changed.
- **T5, regression slope ((a) holds, (b) fails).** With half the clusters treated, CR1 (G-1) stays at or below 0.063 at skewness 4 and 414. With a fifth treated it over-rejects already under Gaussian effects (0.080-0.167) and skewness 414 lowers that rate by 0.013-0.097 instead of raising it.

### Descriptive additions (not hashed)
- **Precision (`src/precision.py`, `results/precision/`).** 290 cells with any joint-method rate in [0.07, 0.15] extended to 2,400 replications (500,400 new); percentile recomputed with 999 resamples everywhere. Every recomputed verdict matched all 418,800 stored replications. The failing set stays at 94 cells (4 out, 4 in, all near 0.10); the 999-resample percentile moves rates by -0.003 on average, at most 0.020.
- **Real-panel anchor (`src/anchor.py`, `results/anchor.json`).** rho is now effect SD over the sampling SD of a cluster mean (the earlier sqrt(12) x effect SD / row noise ignored that real clusters hold 79-319 rows and understated rho 1.6-3.3x; kept as `rho_row_scale`). The three markout panels sit at rho 7.8 / 7.0 / 1.1 with |sample skewness| <= 1.14 (a lower bound), so their shape is undetermined. Daily fill counts across 48 markets (venue x symbol) sit at rho 16.7 with realised skewness 1.98; a fitted lognormal has sigma 1.90 (95% interval 1.59-2.12). Because the 48 markets are the whole population the subset test asks about, the panel is placed by realised skewness, in a column where nothing fails; the map then under-predicts it (t near 0.07 against 0.11-0.18 with replacement), because 7 of 48 markets carry half of all fills. Proposition 1's split on that empirical distribution gives about 0.13 at C = 8 against 0.18 observed.
- **Proposition (note Section 5), a direction result.** P(no draw above sigma) = Phi(sigma)^C; on that event the mean is mu / (2 Phi(sigma)) < mu, and for every C the t statistic is shifted down by sqrt(C) |kappa| sigma_A / s. A noncentral-t approximation of the no-draw rejection rate is within 0.03-0.11 of the simulation at skewness 4 and 11.16 and is not usable at 414.36 (the truncated law has skewness 3.5).

### Amendment 5 (4 Dec 2026, evening; exploratory, locked, pushed and OpenTimestamped before any of it was computed)
Spec `decisions/amendment_5.md`, code `src/amendment5.py`, results `results/amendment5/`.
- **X1, Johnson like for like and stricter power bars.** Johnson's t on the weighted mean (CR1 SE) repairs 30 of 70 cells at skewness 4-11.16 (31 with abstention) against 52 unweighted, with Gaussian size up to 0.087. With power required in the weaker direction (-3s), Johnson repairs at most 8 at the 0.50 bar and at most 1 at 0.60; percentile-t keeps 35 at 0.50 and 0 at 0.70; Mammen wild keeps 22 / 19 / 14 at 0.50 / 0.60 / 0.70. No method repairs any cell at 414.36 except Johnson (at most 4).
- **X2, slope with a fifth treated.** Panels whose treated group drew a tail cluster almost never reject (0-0.072; the CR1 SE is 1.8-11.5x larger); panels whose treated group drew none reject at 0.07-0.38 with negative sign. Skewness lowers the average by moving panels into the first group. The expectation held only in part: at 414.36 neither group holds a tail cluster in 29-83% of panels and their low rate is unexplained.
- **X3, real panel.** On 2,000 random subsets of C of the 48 fill-count markets, testing the full-panel mean: t rejects 0.149 / 0.110 / 0.059 at C = 8 / 13 / 20 (all below the truth); percentile 0.274 / 0.142 / 0.072; S1 withholds 33 / 65 / 90% of subsets, and t rejects 3 / 2 / 2% of withheld against 21 / 28 / 40% of let-through subsets. Percentile-t (0.099 at C = 8) and weighted Johnson (0.049) hold 10%. Subsets of a finite population of 48 vary less than independent draws, which is part of why the rates fall with C.

### Amendment 6 (4 Dec 2026, 17:35; exploratory, locked, pushed and OpenTimestamped before anything about the panel was computed)
Spec `decisions/amendment_6.md`, data `data/top50_logret.parquet` (hash in `data/top50_logret.sha256`), code `src/amendment6.py`, results `results/amendment6/r1.json`.
- **R1, returns panel.** Daily simple returns of 50 Binance spot coins, 2017-2026 (115,948 coin-days): rho 0.29, realised skewness 0.95, far from the failing region. On 2,000 coin subsets per C, t rejects the full-panel mean 0.029 / 0.022 / 0.015 at C = 8 / 13 / 20 without replacement and 0.033 / 0.048 / 0.044 with replacement; only the percentile bootstrap exceeds 5% (0.092 at C = 8). The locked expectation (t at most 10% at every C) held.

### Amendment 7 (7 Dec 2026, 15:07; exploratory, locked, pushed and OpenTimestamped before its code was written)
Spec `decisions/amendment_7.md`, code `src/amendment7.py`, results `results/amendment7/j1.json`.
- **J1, cluster jackknife (CR3).** CV3 standard error with t(G-1), on the Amendment 4 null and +-3s arms. Gaussian size 0.037-0.070; in the failing cells the null rate is 0.154 at skewness 4-11.16 and 0.328 at 414.36, and it repairs 0 of 70 and 0 of 24 at every power bar. Its standard error is a median 1.01 times CR1's in failing panels, which drew no cluster whose removal moves the estimate. The locked expectation (fewer than half repaired at 4-11.16, none at 414.36) held.

### Amendment 8 (7 Dec 2026, 15:32; exploratory, locked, pushed and OpenTimestamped before its code was written)
Spec `decisions/amendment_8.md`, code `src/amendment8.py`, results `results/amendment8/k.json` (per-cell rows in `results/amendment8/cells/`), log `checks/run_log_amendment8.txt`. Runs on the 94 failing cells and 36 Gaussian controls (C >= 8).
- **Locked expectation: none of the three repairs a majority of failing cells at skewness 4-11.16, none more than 4 of 24 at 414.36. It FAILED for the cluster score bootstrap.**
- **K2, cluster score bootstrap (Chiang, Sasaki and Wang), first 600 panels per cell:** repairs 52/70 at 4-11.16 (weaker direction: 45 at 0.50, 15 at 0.60, 2 at 0.70), 0/24 at 414.36. Gaussian size 0.018-0.048; null rate 0.086 at 4-11.16 (about 0.15 for t), 0.209 at 414.36; power 0.99 / 0.64 at +3s / -3s.
- **K1, Gafarov-Ura analytic critical value:** repairs 8/70 and 0/24; null 0.142 / 0.298.
- **K3, WCR-V and WCU-B (MacKinnon, Nielsen and Webb):** repair 0/70 and 0/24. Their recommended WCR-S equals the Amendment 4 restricted wild bootstrap for a mean.

### Implementation checks for Amendment 8
Both procedures are our own implementations.
- `checks/gu_reproduction.py`: Gafarov and Ura's Design 2 (demeaned exponential, G = 10 to 200). Median critical values match their Table 4 to within 0.003 and rejection rates are within 1.5 Monte Carlo standard errors of their Table 3 at every G.
- `checks/csb_reproduction.py`: a general-regression version of our cluster score bootstrap gives the same bootstrap statistics as `src/amendment8.py` on a weighted mean (max difference 2e-14). Against Chiang, Sasaki and Wang's Section 5 design (K = 5, G = 50) the match is only approximate:
  - First run, 2,000 iterations, targets read by eye: PASS under its rule (CSB 0.958 / 0.960, CR1 0.842 / 0.887 at alpha = 1.5 / 2).
  - `--precise`, 10,000 iterations, fresh seeds, targets read by pixel (CSB 0.961 / 0.970, CR1 0.860 / 0.881), rule committed before running: **FAIL**. CSB 0.948 / 0.959 (z = -4.6 / -4.1); CR1 0.845 / 0.876 (z = -3.1 / -1.0). CR1 has no bootstrap, so part of the gap is in rebuilding their design.
  - Post-hoc diagnostic `CSB_SIZES=lomax` (cluster sizes from 0 instead of 1): much worse (CSB 0.931 / 0.946), so the original reading of the design is the closer one. The gap is unexplained.
  - Direction: our version covers about one point less, so it rejects slightly more often; on the null side the mismatch likely works against the repair result (inferred, not measured; a matching version might also lose power).
- Neither paper's current arXiv version (Chiang et al. v8, 5 Oct 2025; Gafarov-Ura v3, 7 Aug 2026) links to code; checked 7 Dec 2026. Re-check on the day of posting.

### Amendment 9 (7 Dec 2026, 15:59; exploratory, locked, pushed and OpenTimestamped before its code was written)
Spec `decisions/amendment_9.md`, code `src/amendment9.py`, results `results/amendment9/s1.json`. The cluster score bootstrap on the Amendment 5 and 6 subsets (without replacement, 2,000 per C).
- **Locked expectation: at most 10% rejections on fill-count subsets and 5% on return subsets at every C. HELD.**
- Fills: 0.034, 0.020, 0.009 at C = 8, 13, 20 (the t interval: 0.149, 0.110, 0.059). Returns: 0.025, 0.015, 0.005. Below nominal on both panels; power on the subsets was not measured.

### Placing real panels by the chance of missing the heavy clusters (descriptive)
Within the lognormal family, skewness indexes the chance that a panel draws none of the clusters carrying half the mean (U_c > sigma: one in 5 / 9 / 44 at skewness 4 / 11.16 / 414.36). For the whole-population panels the same chance is computed directly: the 7 of 48 fill-count markets carrying half of all fills are missed by a subset of 8 with probability 0.25 without replacement (0.28 with), as for a lognormal at skewness 6, where the map's t rate at rho 16 is 0.17-0.19 against 0.15-0.18 observed. The returns panel (13 heavy coins, 0.07 at C = 8) matches skewness 2 and sits at rho 0.29. Computed in `note/make_a5_assets.py` (`heavy_miss`).

## Lock timing
For Amendments 4, 5 and 6 the amendment was committed, pushed and submitted to OpenTimestamps first; the code was written after that and run only after it. The computations take minutes, which is why results follow the locks by minutes (Amendment 5: lock 17:17, results 17:28). The fill-count panel for Amendment 5 was chosen after its rho and skewness (and those of other activity measures) had been computed, but before any test on it.

## What these results do not show
- Everything is synthetic: one DGP family (centred lognormal effects, right skew only, independent row-level weights, no date shock), at one panel size (12 x 12). Effects correlated with weights, left skew, date shocks and other panel sizes are untested.
- C = 5 is outside both parts by construction (no verdicts for four methods, wild cannot reject), so the size map and the detection rates cover C = 8 to 50.
- The withheld-vs-let-through finding in Part 2 was first seen after the results; its explanation was then tested under Amendment 4 (T2) and held.
- rho = 94 matches the note's 0.42 cell in cluster-effect SD only (Amendment 2a item 1); the note's cell has equal weights and a 40-row x 10-date panel.
- rho is nominal. With row weights the noise in a weighted 12-row cluster mean is about 1.4 times the equal-weight value at weight skew 1.0 (1.65 = sqrt(e) is the many-row limit quoted in Amendment 2).
- Rates are among verdicts for percentile, t, two-way and CGM, and over all panels for wild. Read the verdict rates alongside them, above all in the weight block.
- The note's Table 1 is stale at two two-way entries (weight skew 2.5: 0.051 -> 0.052; 3.5: 0.061 -> 0.049, after the 15 Sep guard fix). Its rows labelled "right-skewed coin effects 0.8 / 1.2 / 2.0" are lognormal sigmas, which correspond to skewness 3.7 / 11.2 / 414.

## Companion note
`docs/withholding-a-verdict.pdf` is the earlier note cited in the paper (Gatto, August 2026): *Withholding a Verdict When the Panel Will Not Support One*. Its code and result files are in https://github.com/DaruFinance/crypto-adverse-selection.

## License
MIT, see `LICENSE`.
