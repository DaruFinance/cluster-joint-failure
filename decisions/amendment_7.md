# Amendment 7, 7 December 2026 (after the Amendment 6 results; exploratory)

I am writing this after every earlier result existed, because the cluster jackknife is now the variance estimator recommended for few or unbalanced clusters and was not among the Amendment 4 alternatives. Nothing here changes an earlier verdict, and the result is labelled exploratory wherever it is reported. The code will be written after this file is pushed and run only after that.

## J1. The cluster jackknife (CR3)
On every cell of the sweep, using the stored cluster means m_c and weights W_c, I compute the leave-one-cluster-out weighted means b_(−c) and the CV3 variance ((G−1)/G) Σ_c (b_(−c) − b)², centred at the full-sample weighted mean b, as in MacKinnon, Nielsen and Webb (2023, Journal of Applied Econometrics). The test rejects when |b − μ0| exceeds the t(G−1) 5 percent critical value times the CV3 standard error, with no abstention.

I run it on the Amendment 4 null arm and on its power arms that shift every cluster mean by +3s and −3s, with s the standard deviation of the weighted mean over the cell's null panels. I report the Gaussian-control size range at C ≥ 8, the mean null rate and power in the failing cells, and the repair count (null rate at most 0.10 and power at least the bar) at bars 0.50, 0.60 and 0.70, with power averaged over the two directions and in the weaker direction, separately for skewness 4 to 11.16 and for 414.36.

I expect CR3 to repair fewer than half of the failing cells at skewness 4 to 11.16 and none at 414.36. Its reference distribution is symmetric like CR1's and CR2's, so a larger standard error can lower the null rate but cannot remove the one-sided error.

## Not fixed here
Wild bootstrap variants that use CV3 or jackknife-based bootstrap samples are not run.
