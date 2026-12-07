# Amendment 9, 7 December 2026 (after the Amendment 8 results; exploratory)

The cluster score bootstrap was the one method in Amendment 8 that repaired most failing cells, and it has not been run on the real panels. I fix that test now, before its code is written; the code will be written after this file is pushed and run only after that.

## S1. The cluster score bootstrap on the real-panel subsets
On exactly the subsets of Amendment 5 test X3 (fill counts, 48 markets, `SeedSequence([70, C, draw])`, first draw = the subset of C markets without replacement) and of Amendment 6 test R1 (daily returns, 50 coins, `SeedSequence([80, C, draw])`, without replacement), for C ∈ {8, 13, 20} and 2,000 subsets each, I run the cluster score bootstrap exactly as in Amendment 8 K2: M = 999, resample size by Chiang, Sasaki and Wang's Algorithm 1 (q = 0.99, φ(G) = G^0.99), data statistic t = (b − μ0)/σ̂ with the CR1 scale G/(G−1), equal-tailed 5 percent test, where μ0 is the full-panel mean and the bootstrap is run on the subset's own cluster means and weights. Seeds for the bootstrap draws are `SeedSequence([92, panel, C, draw, candidate])` with panel 0 for fills and 1 for returns. I report the rejection rate per C next to the existing columns of the real-panel table.

## Expectation
On the fill counts the cluster score bootstrap rejects the full-panel mean in at most 10 percent of subsets at every C, and on the returns in at most 5 percent at every C.
