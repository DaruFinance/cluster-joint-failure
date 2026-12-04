# Amendment 4, 4 December 2026

I am writing this after every result in `results/` and after the first draft of the note. It fixes three new tests before I run any of them: what I run, what I expect and the bar each one must clear. I timestamp it outside my machine with a pushed GitHub commit and an OpenTimestamps proof before any code for these tests runs, and it leaves Amendments 2, 2a and 3 as they stand.

Throughout, the failing cells are the 94 primary failing cells of Amendment 2 (B7). Panels are the sweep's own panels, regenerated from `SeedSequence([20, cell_id, rep])`; new bootstrap draws come from `SeedSequence([30, cell_id, rep, k])` with k the method's position in the T3 list. The null and both δ arms reuse the same bootstrap draws, and S1 withholds with the thresholds in `results/thresholds.json`.

Rejection rates and sizes count over a method's verdicts, while withhold rates count over panels. A pooled rate sums both counts over the relevant cells.

## T2. The mechanism, tested directly
For each panel of each failing cell I replay panel()'s lognormal draws L_c from the sweep's stream (after its 12 date normals), set Z_c = log(L_c)/σ and flag the panel as a tail draw when any Z_c > σ. For tail-draw against no-draw panels I report the t interval's rejection rate among its verdicts and the S1 withhold rate. I also report rejections split by the sign of the estimate and the size of the one-sided 5% t test of a positive mean (the direction of the long tail), with the t interval's SE and degrees of freedom.

Prediction (a): the pooled t rejection rate on no-draw panels is at least twice the rate on tail-draw panels, and it is higher in at least 80% of the failing cells where both groups hold 30 or more verdicts. Prediction (b): S1 withholds tail-draw panels at a higher rate than no-draw panels both pooled and in at least 80% of the failing cells where both groups hold 30 or more panels; more than half of all withheld panels are tail draws. Prediction (c): the one-sided test in the tail direction has pooled size at most 0.05 and no cell above 0.10.

If (a) or (b) fails, the account in Sections 3.1 and 4.3 of the note is wrong and the note says so.

## T3. Methods that might repair the failure
On every cell of the grid, with no abstention rule, I run six two-sided 5% tests: (1) the cluster-robust t (CR1) with G−1 degrees of freedom; (2) CR2 with Bell–McCaffrey degrees of freedom; (3) the studentized (percentile-t) pairs cluster bootstrap with 999 resamples and an equal-tailed interval; (4) the restricted wild cluster bootstrap-t with Mammen weights, 999 draws and the symmetric p-value; (5) the same with Webb six-point weights; (6) Johnson's skewness-adjusted t on the unweighted cluster means with G−1 degrees of freedom. CR1 here and in T5 multiplies the sandwich by G/(G−1) times (N−1)/(N−k).

For the power arm I add δ = +3s and δ = −3s to every observation of the same panels, where s is the standard deviation of the weighted mean over the cell's null panels. A method repairs a failing cell when its null rejection rate is at most 0.10 and its power averaged over the two signs of δ is at least 0.50. My prediction is that at least one method repairs a majority of the failing cells at skewness 4 to 11.16, while no method repairs a majority of the failing cells at skewness 414.36.

## T5. A regression slope
My model is y = α + βD_c + u_c + e with β = 0 and a binary cluster-level treatment D_c on the first round(πC) clusters. Here u_c are the same centred lognormal effects scaled by ρ/√12 and e ~ N(0,1), with row weights exp(V_i) for V_i ~ N(0,1) per row independent of u; the slope comes from weighted least squares. Panels come from the sweep's panel() in its own draw order, using `SeedSequence([50, cell_index, rep])` for the panels and `SeedSequence([60, cell_index, rep])` for bootstrap draws.

The grid crosses C ∈ {8, 20, 50}, skewness {0, 4, 414.36}, treated share π ∈ {0.5, 0.2} and ρ ∈ {16, 94}, giving 36 cells of 600 panels each. On the slope I run the note's t, CR1 with G−1, CR2 with Bell–McCaffrey and the restricted wild bootstrap-t with Rademacher weights and 999 draws. The note's t takes the Kish count of the cluster weight totals as in B5, uses one less than its floor as degrees of freedom and abstains below 5.

For CR1 with G−1 I predict (a) that at π = 0.5 every cell with skewness 4 or 414.36 rejects at most 0.10, and (b) that at π = 0.2 the rate at skewness 414.36 exceeds the rate at skewness 0 by at least 0.05 at every C and ρ.

## Not fixed here
The real-panel anchor, the precision reruns and the changes to the text are descriptive, so this amendment leaves them out.
