# Amendment 8, 7 December 2026 (after the Amendment 7 results; exploratory)

I am writing this after every earlier result existed. The note named three recent procedures as untested; this amendment tests them. Everything below is exploratory and fixed now, before any of its code is written; the code will be written after this file is pushed and run only after that.

## Scope and arms
All four methods run on the 94 failing cells and on the 36 Gaussian control cells of the main grid with C ≥ 8, using the stored cluster means m_c and weights W_c, on the Amendment 4 null arm and its power arms (every cluster mean shifted by +3s and −3s, s the standard deviation of the weighted mean b over the cell's null panels). The hypothesis tested is that the mean is 0, at the 5 percent level, two-sided, with no abstention. Results are reported as in Amendments 4 and 7: Gaussian size range, mean null rate and power in the failing cells, and repair counts at bars 0.50, 0.60 and 0.70 with power averaged and in the weaker direction, separately for skewness 4 to 11.16 and 414.36.

The weighted mean is least squares of the rows on a constant with the row weights, so in the notation of each paper X_g'X_g = W_c, X_g'y_g = W_c m_c and the score of cluster c is W_c(m_c − b).

## K1. Gafarov and Ura (2026), analytic critical value
With Π = G/ΣW, e_c = Π W_c (m_c − b), σ̂² = mean(e_c²) and t = √G b / σ̂, reject when |t| exceeds cv = z − q̂₂(z)/G with z = Φ⁻¹(0.975). Here ω₁ = e_c/σ̂ and ω₂ = (ω₁, Π W_c ω₁); Γ₁₁ = −mean((Π W_c)²), Γ₁₂ = 1, Γ₂₂ = 0; μ₁,₂ = mean(ω₁ω₂), μ₂,₂ = mean(ω₂'Γω₂), μ₁,₁,₁ = mean(ω₁³), μ₁,₁,₁,₁ = mean(ω₁⁴); ν and k as in their Section 2.2; q₂(z) = −[½(k₂+k₁²)He₁(z) + (1/24)(k₄+4k₁k₃)He₃(z) + (1/72)k₃²He₅(z)]. No truncation of the moment estimates.

## K2. Chiang, Sasaki and Wang (2025), cluster score bootstrap
Data statistic t = b/σ̂ with σ̂² = (G/(G−1)) Σ(W_c(m_c − b))² / (ΣW)². For a resample size β, draw M = 999 multinomial count vectors w (β trials, probability 1/G each); δ_j = (G/β) Σ w_c W_c m_c / ΣW, σ_j² = (G/β)² Σ w_c (W_c(m_c − δ_j))² / (ΣW)², T_j = (δ_j − b)/σ_j, dropping non-finite T_j. Reject when t is below the 0.025 or above the 0.975 quantile of the T_j. The resample size is chosen by their Algorithm 1 with q = 0.99 and φ(G) = G^0.99: candidates are the distinct values of ⌈0.99^ℓ G^0.99⌉, ℓ ≥ 1, that are at least 2; the chosen size minimises the Kolmogorov distance between the bootstrap distributions of consecutive candidates, ties going to the largest. Because this is the costly method and the machine is limited to one core, K2 runs on the first 600 replications of each cell (every cell has at least 600). Seeds SeedSequence([90, cell, rep, arm, candidate]).

## K3. MacKinnon, Nielsen and Webb (2023), jackknife wild bootstraps
For a mean with the null fixing the only parameter, their recommended WCR-S uses restricted scores W_c(m_c − 0) unchanged, so it coincides with the restricted wild bootstrap of Amendment 4 already reported. I run the two variants that change something here, with Webb six-point weights and B = 999 (seeds SeedSequence([91, cell, rep, arm])):
- WCR-V: restricted scores s_c = W_c m_c, CV3 standard errors in the data and bootstrap statistics.
- WCU-B: modified unrestricted scores ś_c = ΣW (b − b_(−c)), CV3 standard errors in both.
Bootstrap estimate δ* = Σ v_c s_c / ΣW, leave-one-out δ*_(c) = (Σ v s − v_c s_c)/(ΣW − W_c), se* = sqrt(((G−1)/G) Σ(δ*_(c) − δ*)²); reject when the share of |δ*/se*| at least |t| is below 0.05, with t = b / CV3(b).

## Expectation
No method in K1 to K3 repairs a majority of the failing cells at skewness 4 to 11.16, and none repairs more than 4 of the 24 at 414.36, the count Johnson's t reached. The panels that reject falsely are those that drew no tail cluster, so a correction estimated from the observed clusters (K1), a resample of them (K2) or a jackknife over them (K3) sees too little skewness to move the critical value enough.
