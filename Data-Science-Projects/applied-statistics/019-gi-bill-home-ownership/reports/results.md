### Fuzzy RD estimates of the effect of veteran status on home ownership

| Specification | n | First stage (pp) | Effect of veteran status (pp) | Lower 95% | Upper 95% |
|---|---|---|---|---|---|
| Main: linear, triangular, h = 12 | 56,901 | -12.1 | 18.6 | 4.7 | 32.6 |
| Main + state fixed effects and race | 56,901 | -12.1 | 17.6 | 3.3 | 31.8 |
| Quadratic, h = 12 | 56,901 | -5.0 | 48.6 | 0.1 | 97.1 |
| Uniform kernel, h = 12 | 56,901 | -15.4 | 15.4 | 5.2 | 25.6 |
| Donut: drop |x| < 1 | 52,402 | -17.6 | 12.5 | 2.6 | 22.3 |
| White men | 50,841 | -12.6 | 20.6 | 4.3 | 36.9 |
| Nonwhite men | 6,060 | -8.1 | -8.8 | -35.3 | 17.7 |

_Running variable: quarter of birth relative to the cutoff. Standard errors clustered by quarter of birth._

### Reduced-form jumps in home ownership at placebo cutoffs

| Placebo cutoff | Jump in ownership (pp) | Lower 95% | Upper 95% |
|---|---|---|---|
| -24 | -1.4 | -2.8 | -0.0 |
| -20 | -0.5 | -1.6 | 0.6 |
| -16 | 0.6 | -0.7 | 1.8 |
| -12 | 0.2 | -1.5 | 2.0 |
| -8 | 1.4 | -1.1 | 3.9 |
| +8 | 1.6 | 0.4 | 2.8 |
| +12 | -0.5 | -1.8 | 0.8 |

_Each placebo uses only cohorts on one side of the true cutoff, with bandwidth min(12, distance to the true cutoff)._

### Key quantities

| Quantity | Value |
|---|---|
| n | 214,144 |
| n_states | 52 |
| n_quarters | 84 |
| x_min | -54.5 |
| x_max | 28.5 |
| pct_vet | 49.7 |
| pct_own | 40.0 |
| pct_vet_early | 76 |
| pct_vet_late | 0 |
| n_window | 56,901 |
| vet_left | 50 |
| vet_right | 38 |
| fs | -12.1 |
| fs_ci | -12.1 (95% CI -17.3 to -7.0) |
| rf | -2.3 |
| rf_ci | -2.3 (95% CI -3.7 to -0.8) |
| fz | 18.6 |
| fz_ci | 18.6 (95% CI 4.7 to 32.6) |
| fs_t | -4.6 |
| fz_se_ratio | 1.0 |
| fz_cov | 17.6 |
| fz_cov_ci | 17.6 (95% CI 3.3 to 31.8) |
| bal_nonwhite | 0.1 |
| bal_nonwhite_ci | 0.1 (95% CI -0.9 to 1.1) |
| dens | -1.6 |
| dens_ci | -1.6 (95% CI -7.1 to 3.8) |
| kink_vet | -1.80 |
| kink_vet_t | -3.2 |
| kink_own | -0.05 |
| kink_own_ci | -0.05 (95% CI -0.42 to 0.31) |
| rkd | 2.9 |
| slope_vet_left | -0.89 |
| quad | 48.6 |
| donut_est | 12.5 |
| white_est | 20.6 |
| nonwhite_est | -8.8 |
| bw_min | 15.9 |
| bw_max | 71.2 |
| bw_small_fs | -2.8 |
| bw_small_est | 71.2 |
| bw_big_min | 15.9 |
| bw_big_max | 18.6 |
| n_placebo_sig | 2 |
| n_placebo | 7 |
| placebo_max_abs | 1.6 |
| runtime_min | 0.1 |
