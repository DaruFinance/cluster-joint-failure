# Amendment 5, 4 December 2026 (after the Amendment 4 results; exploratory)

I am writing this after every result of Amendments 2 to 4 existed and after a review of the second draft, so nothing here changes an earlier verdict. Everything below is labelled exploratory wherever it is reported, and I fix it now, before any of it is computed.

## X1. Johnson's t, like for like
Amendment 4 ran Johnson's t on the unweighted cluster means without abstention. I add the weighted version on the estimate the failing methods use: with b the weighted mean, s_c = W_c(m_c − b), the CR1 standard error and γ = Σs_c³ / (Σs_c²)^{3/2}, the statistic is t + (γ/6)(1 + 2t²) with G−1 degrees of freedom. I run it with no abstention and with the note's abstention (Kish count below 5).

For all three Johnson variants and for every Amendment 4 method I report the repair count at power bars 0.50, 0.60 and 0.70, and with power taken in the weaker direction instead of the average, all on the Amendment 4 null and power panels.

## X2. Why few treated clusters lower the slope's rejection rate
In the T5 cells with treated share 0.2 and skewness 4 or 414.36, I replay the latent draws and split panels by whether the treated group and whether the control group drew a cluster with U_c > σ. For each of the four groups I report the share of panels, CR1's rejection rate and the share of rejections with a negative slope. My expectation is that the control group almost always holds a tail draw, which widens the standard error, and that rejections concentrate where the treated group drew none.

## X3. A real panel inside the region
My panel is the daily fill counts of the true-aggressor rule in `crypto-adverse-selection` (`reproduce/panels/sign_rule_coindays.csv`, rule `true`), with one cluster per venue and symbol (48 markets) and one row per market-day. The estimand is the mean fills per market-day over all 48 markets. For C ∈ {8, 13, 20} I draw 2,000 sets of C markets without replacement (`SeedSequence([70, C, draw])`) and run on each the percentile bootstrap, the note's t, the exact sign-flip test, CR2 with Bell–McCaffrey, the percentile-t bootstrap and both Johnson variants, testing the full-panel mean.

On the same draws I apply the S1 thresholds of `results/thresholds.json` at that C and report the t rate among withheld and let-through draws. I expect the note's t to reject the true mean in more than 10% of draws at C = 8 and the screen to let through draws that reject more often than those it withholds.

## Not fixed here
The proposition in Section 5 of the note is analytic, while the ρ correction for the real panels (sampling noise from each panel's own rows, not 12) and the text changes are descriptive.
