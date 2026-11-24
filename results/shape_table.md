# Shape-statistic table (primary failure definition: all four > 0.10)

| candidate | false-withhold (main, SE) | detection all failing (SE) | skew 0.5 | skew 1 | skew 2 | skew 4 | skew 6 | skew 8 | skew 11.16 | skew 414.36 | meets bar |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_abs_skew | 0.047 (0.001) | 0.714 (0.002), 94 cells | - [0] | - [0] | - [0] | 0.580 [14] | 0.677 [12] | 0.709 [15] | 0.754 [29] | 0.765 [24] | False |
| s2_max_median | 0.051 (0.001) | 0.482 (0.002), 94 cells | - [0] | - [0] | - [0] | 0.279 [14] | 0.377 [12] | 0.437 [15] | 0.510 [29] | 0.645 [24] | False |
| s3_median_side | 0.015 (0.001) | 0.475 (0.002), 94 cells | - [0] | - [0] | - [0] | 0.263 [14] | 0.420 [12] | 0.475 [15] | 0.517 [29] | 0.577 [24] | False |
| s4_heavy_weight | 0.051 (0.001) | 0.119 (0.001), 94 cells | - [0] | - [0] | - [0] | 0.144 [14] | 0.044 [12] | 0.047 [15] | 0.138 [29] | 0.165 [24] | False |

Thresholds per C (withhold when stat > threshold):

| candidate | C=5 | C=8 | C=11 | C=13 | C=20 | C=30 | C=50 |
|---|---|---|---|---|---|---|---|
| s1_abs_skew | 0.884 | 1.013 | 0.996 | 0.982 | 0.889 | 0.814 | 0.673 |
| s2_max_median | 4.941 | 5.140 | 5.702 | 5.415 | 5.340 | 5.524 | 5.575 |
| s3_median_side | 0.800 | 0.750 | 0.636 | 0.692 | 0.650 | 0.600 | 0.580 |
| s4_heavy_weight | 0.528 | 0.609 | 0.546 | 0.547 | 0.567 | 0.557 | 0.546 |

Sensitivity (detection over failing cells / number of failing cells):

| candidate | primary_0.10 | cut_0.15 | cut_0.20 | strict_0.10 |
|---|---|---|---|---|
| s1_abs_skew | 0.714 / 94 | 0.725 / 51 | 0.740 / 24 | 0.743 / 61 |
| s2_max_median | 0.482 / 94 | 0.506 / 51 | 0.603 / 24 | 0.516 / 61 |
| s3_median_side | 0.475 / 94 | 0.478 / 51 | 0.543 / 24 | 0.500 / 61 |
| s4_heavy_weight | 0.119 / 94 | 0.140 / 51 | 0.140 / 24 | 0.134 / 61 |
