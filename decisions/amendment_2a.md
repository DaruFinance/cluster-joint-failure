# Amendment 2a, 24 November 2026 (after the pre-run code review, before any sweep cell)

Changes nothing in what is measured. Corrects wording in Amendment 2 and records provenance rules.

1. **B10 caption.** rho = 94 gives the same cluster-effect SD (27.1) as the note's 0.42 cell; it is not the same cell. The note's cell has equal weights, 40 rows per cluster and 10 dates (rho about 171 in these units); here weights are skewed 1.0 and the panel is 12 x 12. The figure caption says "same cluster-effect SD as the note's 0.42 cell". Amendment 1 A2's "matches the note's 0.42 cell" is read the same way.
2. **B6.** Verdict rate and unconditional rate divide by the cell's own replication count (600, 1,800 or 3,600), not by 600.
3. **Provenance (B6).** Every cell row carries the SHA-256 of the sweep code, the project git HEAD, the repo commit and the seed rule. The run refuses to start with uncommitted changes in src/ or decisions/, and refuses to resume over cells written by other code.
4. **Stored per replication** in addition to B6: the raw cluster means and cluster weight totals (so any shape statistic can be recomputed without rerunning the estimators), and a flag for percentile verdicts with zero-width intervals (counted and reported; not expected with continuous data).
5. **Known, accepted:** `boot_seed` is drawn from 2^31 values, so about 41 of the 418,800 replications will share a bootstrap seed with a replication in another cell (on different panels); at C = 30 and 50 the wild test's random signs start from the same seed as the bootstrap. Neither affects any marginal rate. SeedSequence([20, 0, 0]) equals SeedSequence(20), so cell 0 replication 0 shares its panel with the repo-seeded fence; harmless.
6. **Direction.** S1 stays two-sided (|skewness|) as locked; a one-sided variant would be a fifth candidate and is not added.
