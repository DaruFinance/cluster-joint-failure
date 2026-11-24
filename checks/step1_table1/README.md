# Step 1: the note's Table 1 reproduced before anything is changed (24 Nov 2026)

Spec rule: a reimplementation must reproduce the note's Table 1 to two digits before anything is changed. This project reuses the repo's estimators, so the gate is applied to the repo code itself.

- `src_7050557/` and `src_64334ea/`: `git archive` of `makercex/` and `reproduce/analysis/interval_coverage.py` at the two commits (clean exports, the repo was not touched).
- Ran `python reproduce/analysis/interval_coverage.py` (600 reps, seed 20, OPENBLAS 1 thread) in each export: `rebuilt_<commit>.json`, logs `log_*.txt`, `time_*.txt` (7050557 2:10, 64334ea 2:59 wall).
- `shipped_<commit>.json`: the repo's `reproduce/coverage_sweep.json` at that commit.

Results
1. Commit 7050557 (26 Aug 2026), the source of the note's Table 1: rebuilt file IDENTICAL to shipped (byte-identical; 186 top-level rate fields compared by my script, 226 numeric leaves by the checker).
2. All 95 entries printed in the note's Table 1 (19 conditions x 4 rates + verdict rate), matched by condition name, equal the rebuilt values at the printed precision: 0 mismatches (`table1_vs_tex.txt`).
3. Commit 64334ea (HEAD, the code this project imports): rebuilt file IDENTICAL to shipped (21 conditions + 4 paper-configuration rows; byte-identical).
4. Table 1 vs HEAD: the only differences are the two-way rate at weight skew 2.5 (0.051 -> 0.052) and 3.5 (0.061 -> 0.049). Cause: commit 78d0db0 (15 Sep) made the abstention guard check the smaller of the two effective counts (clusters and dates) instead of clusters only (`makercex/inference.py`, `n_eff_binding`). HEAD also adds the sigma 0.44 and 0.55 rows and renames the skew rows to sigma; the shared rows are unchanged at printed precision (the weight skew 1.5 two-way moves in the fourth digit, 0.041667 -> 0.041736, from the same guard change).

Gate: PASSED. The sweep imports HEAD (64334ea); the note's Table 1 is stale at two two-way entries, which the write-up should say.

Independent check (parallel agent, 24 Nov): all four claims CONFIRMED (exports byte-equal to git; 95/95 Table 1 entries; cause pinned by re-running weight skew 3.5 from both commits: only two-way moves, 0.0609 -> 0.0491; fresh re-run of the sigma 2.0 row bit-equal). Also noted for the write-up: the note's 'right-skewed coin effects 0.8 / 1.2 / 2.0' are lognormal sigmas (skewness 3.7 / 11.2 / 414).
