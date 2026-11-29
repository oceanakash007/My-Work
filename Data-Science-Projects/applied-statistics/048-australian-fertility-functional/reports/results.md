### Accuracy of age-specific fertility forecasts (9 regions, 18 origins 1995-2012, horizons 1-10 years)

| Method | MAE h=1 | MAE h=5 | MAE h=10 | MAE (all h) | TFR abs. error (all h) | TFR bias (all h) |
|---|---|---|---|---|---|---|
| Naive (last year's curve) | 3.17 | 5.88 | 8.98 | 6.17 | 0.126 | +0.008 |
| Age-wise random walk with drift | 3.15 | 5.78 | 9.32 | 6.19 | 0.145 | +0.026 |
| Lee-Carter | 6.04 | 8.15 | 11.16 | 8.51 | 0.137 | +0.030 |
| FDM (random walk with drift) | 3.50 | 5.40 | 8.32 | 5.76 | 0.126 | +0.006 |
| FDM (damped trend) | 3.95 | 6.30 | 9.69 | 6.71 | 0.140 | +0.032 |

_MAE: mean absolute error of births per 1000 women, averaged over single years of age 15-49. TFR: total fertility rate (births per woman)._

### Mean absolute error (births per 1000 women) by region, all horizons

| Region | Naive (last year's curve) | Age-wise random walk with drift | Lee-Carter | FDM (random walk with drift) | FDM (damped trend) |
|---|---|---|---|---|---|
| Australia | 5.12 | 4.85 | 6.10 | 4.60 | 4.95 |
| Australian Capital Territory | 7.04 | 6.48 | 11.17 | 5.95 | 7.82 |
| New South Wales | 5.60 | 4.84 | 6.07 | 4.60 | 4.90 |
| Northern Territory | 8.49 | 8.36 | 14.89 | 8.63 | 10.48 |
| Queensland | 5.87 | 6.02 | 7.25 | 5.42 | 6.89 |
| South Australia | 5.08 | 6.14 | 6.08 | 5.08 | 5.62 |
| Tasmania | 7.64 | 8.41 | 11.68 | 7.44 | 8.21 |
| Victoria | 5.34 | 5.12 | 7.31 | 5.03 | 5.58 |
| Western Australia | 5.33 | 5.44 | 6.09 | 5.04 | 5.93 |

### Key quantities

| Quantity | Value |
|---|---|
| n_regions | 9 |
| first_year | 1975 |
| last_year | 2022 |
| age_min | 15 |
| age_max | 49 |
| tfr_1975 | 2.15 |
| tfr_2001 | 1.74 |
| tfr_2008 | 2.02 |
| tfr_2022 | 1.63 |
| tfr_min_year | 2020 |
| mab_first | 26.2 |
| mab_last | 30.9 |
| var_pc_one | 88.8 |
| var_pc_k | 99.5 |
| n_forecasts | 1,620 |
| mae_naive | 6.17 |
| maeone_naive | 3.17 |
| maeten_naive | 8.98 |
| tfr_naive | 0.126 |
| tfrbias_naive | +0.008 |
| mae_agerwd | 6.19 |
| maeone_agerwd | 3.15 |
| maeten_agerwd | 9.32 |
| tfr_agerwd | 0.145 |
| tfrbias_agerwd | +0.026 |
| mae_lc | 8.51 |
| maeone_lc | 6.04 |
| maeten_lc | 11.16 |
| tfr_lc | 0.137 |
| tfrbias_lc | +0.030 |
| mae_fdmrwd | 5.76 |
| maeone_fdmrwd | 3.50 |
| maeten_fdmrwd | 8.32 |
| tfr_fdmrwd | 0.126 |
| tfrbias_fdmrwd | +0.006 |
| mae_fdmdamp | 6.71 |
| maeone_fdmdamp | 3.95 |
| maeten_fdmdamp | 9.69 |
| tfr_fdmdamp | 0.140 |
| tfrbias_fdmdamp | +0.032 |
| best_mae | FDM (random walk with drift) |
| best_tfr | Naive (last year's curve) |
| maeearly_naive | 6.44 |
| maelate_naive | 5.90 |
| maeearly_agerwd | 5.47 |
| maelate_agerwd | 6.90 |
| maeearly_lc | 8.60 |
| maelate_lc | 8.43 |
| maeearly_fdmrwd | 5.47 |
| maelate_fdmrwd | 6.04 |
| maeearly_fdmdamp | 5.76 |
| maelate_fdmdamp | 7.66 |
| n_regions_fdmdamp_best | 0 |
| n_regions_naive_best | 1 |
| d_rwd_naive | -0.41 |
| d_rwd_naive_ci | -0.41 (95% CI -0.64 to -0.19) |
| d_damp_rwd | +0.95 |
| d_damp_rwd_ci | +0.95 (95% CI +0.68 to +1.22) |
| d_lc_naive | +2.35 |
| d_lc_naive_ci | +2.35 (95% CI +1.83 to +2.87) |
| d_tfr_rwd_naive | +0.000 |
| d_tfr_rwd_naive_ci | +0.000 (95% CI -0.007 to +0.007) |
| n_regions_fdmrwd_best | 7 |
| runtime_min | 0.1 |
