# Amendment 3, 27 November 2026 (AFTER the results; exploratory only)

Written after every result in `results/` existed and after the literature check for the note. Nothing here changes any pre-registered number, the failure definition, the four locked candidates or the headline. It adds one exploratory comparison, labelled as such wherever it is reported.

## Why
The literature check found two outcome-aware diagnostics that a reader will expect to see next to S1-S4:
- MacKinnon, Nielsen and Webb (2023, summclust; and their 2023 guide) tell users to inspect the leave-one-cluster-out estimates and to worry when one cluster moves the estimate a lot. They give no threshold and no detection rates.
- Chiang, Sasaki and Wang (arXiv 2308.10138) tie the failure of cluster-robust inference under heavy tails to the largest cluster score dominating the sum of squared scores.
Both are computable from the stored cluster means and cluster weight totals, so they can be compared without rerunning any estimator.

## E1. Two exploratory statistics (fixed now, before they are computed)
For a panel with cluster means m_g and cluster weight totals W_g, let b = sum(W m) / sum(W) (the weighted mean the estimators target) and s_g = W_g (m_g - b).
- **E1a, largest score share:** max_g s_g^2 / sum_g s_g^2.
- **E1b, largest leave-one-out shift:** max_g |b_(-g) - b| / (sqrt(sum_g s_g^2) / sum(W)), with b_(-g) the weighted mean without cluster g. The denominator is the cluster-robust SE of b without small-sample factor, so the statistic is scale-free.

## E2. Calibration and evaluation (same rules as Amendment 2 B9)
- Calibration panels are regenerated from the B9 seeds (SeedSequence([10000, C, rho_index, rep]), 600 per C and rho, Gaussian control, weight skew 1.0). Check before use: S1 recomputed on the regenerated panels must equal the stored `results/calibration.npz` column exactly.
- Threshold per C pooled over rho: the smallest calibration value v with share(stat > v) <= 0.05; withhold when stat > v.
- False-withhold on the main grid's skewness-0 cells; detection on the 94 primary failing cells; the t interval's rejection rate among panels withheld and let through, pooled. Same pooled-SE formula as B9.
- Reported in the note as exploratory, after the pre-registered table, with the selection caveat (two more candidates seen after the results).

## E3. Output
`src/exploratory_influence.py` writes `results/exploratory_influence.json`. It reads only stored arrays and regenerated calibration panels.
