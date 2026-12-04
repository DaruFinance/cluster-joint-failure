# Amendment 6, 4 December 2026 (after the Amendment 5 results; exploratory)

I am fixing one test before computing anything about its panel, including its ρ and its shape. The code will be written after this file is pushed and run only after that.

## R1. A panel of returns
My panel is the daily simple returns, e^r − 1 for each log return r, of the 50 Binance spot coins in `top50_logret.parquet` (2017-08-17 to 2026-09-30), built from public hourly klines by an earlier study of mine and copied into `data/` with its SHA-256. One cluster is one coin and one row is one coin-day with a return. The estimand is the mean daily return over all coin-days, so coins with longer histories weigh more.

For C ∈ {8, 13, 20} I draw 2,000 sets of C coins without replacement (`SeedSequence([80, C, draw])`) and 2,000 with replacement (`SeedSequence([81, C, draw])`). On each set I run the same methods as test X3 of Amendment 5, testing the full-panel mean, with the S1 thresholds at that C. I report ρ (effect SD over the sampling SD of a coin mean) and the realised skewness of the 50 coin means, as for the other real panels.

I expect the note's t to reject in at most 10% of sets at every C, because daily noise should be large next to the spread of mean returns across coins.

## Not fixed here
For the fill-count panel, the with-replacement rates and the share of the mean carried by its largest markets were computed before this file and are descriptive.
