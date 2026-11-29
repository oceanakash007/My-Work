### Accuracy of 12-month-ahead forecasts (907 series-origins; 50 intermittent or lumpy)

| Method | MASE (all) | RMSSE (all) | MASE (int./lumpy) | Median MASE (int./lumpy) | RMSSE (int./lumpy) | Scaled bias (int./lumpy) |
|---|---|---|---|---|---|---|
| Zero | 7.170 | 4.772 | 7.885 | 0.269 | 2.051 | -7.885 |
| Naive | 2.134 | 1.554 | 2.859 | 0.307 | 1.040 | -1.968 |
| Seasonal naive | 1.213 | 0.816 | 5.263 | 0.251 | 1.444 | -4.491 |
| Mean of last 12 | 2.269 | 1.457 | 5.241 | 0.304 | 1.364 | -4.491 |
| SES | 2.195 | 1.584 | 3.511 | 0.342 | 1.152 | -2.895 |
| Damped ETS (seasonal) | 1.031 | 0.699 | 4.248 | 0.299 | 1.176 | +1.186 |
| Croston | 2.407 | 1.520 | 7.107 | 0.369 | 1.775 | -6.458 |
| SBA | 2.469 | 1.569 | 7.138 | 0.356 | 1.783 | -6.530 |
| TSB | 2.355 | 1.507 | 6.188 | 0.354 | 1.546 | -5.482 |

_MASE and RMSSE scale errors by the in-sample one-step naive error; scaled bias is the mean forecast minus actual over the MASE scale (positive = over-forecast). Lower MASE/RMSSE is better._

### Mean MASE / RMSSE by demand class (Syntetos-Boylan-Croston)

| Class | N | Zero | Seasonal naive | SES | Damped ETS (seasonal) | SBA | TSB |
|---|---|---|---|---|---|---|---|
| Smooth | 426 | 11.65 / 8.03 | 1.58 / 1.28 | 2.11 / 1.71 | 1.22 / 1.01 | 2.36 / 1.85 | 2.22 / 1.76 |
| Erratic | 431 | 2.66 / 1.87 | 0.38 / 0.28 | 2.13 / 1.51 | 0.47 / 0.34 | 2.04 / 1.26 | 2.04 / 1.25 |
| Intermittent | 30 | 7.55 / 2.36 | 3.85 / 1.45 | 3.44 / 1.23 | 3.34 / 1.15 | 6.35 / 1.95 | 4.93 / 1.58 |
| Lumpy | 20 | 8.38 / 1.58 | 7.39 / 1.44 | 3.62 / 1.03 | 5.60 / 1.22 | 8.32 / 1.53 | 8.07 / 1.50 |

_Classes from the training data at each origin: ADI cut-off 1.32, CV$^2$ cut-off 0.49._

### Key quantities

| Quantity | Value |
|---|---|
| n_keys | 336 |
| n_months | 204 |
| first | Jul 1991 |
| last | Jun 2008 |
| excl_never | 6 |
| excl_late_start | 66 |
| excl_ended | 95 |
| excl_short | 0 |
| n_series | 306 |
| n_cases | 907 |
| n_smooth | 426 |
| n_erratic | 431 |
| n_intermittent | 30 |
| n_lumpy | 20 |
| pct_il | 6 |
| pct_il_safety | 62 |
| pct_safety_all | 51 |
| mase_all_zero | 7.170 |
| rmsse_all_zero | 4.772 |
| mase_il_zero | 7.885 |
| mdmase_il_zero | 0.269 |
| rmsse_il_zero | 2.051 |
| bias_il_zero | -7.885 |
| mase_all_naive | 2.134 |
| rmsse_all_naive | 1.554 |
| mase_il_naive | 2.859 |
| mdmase_il_naive | 0.307 |
| rmsse_il_naive | 1.040 |
| bias_il_naive | -1.968 |
| mase_all_snaive | 1.213 |
| rmsse_all_snaive | 0.816 |
| mase_il_snaive | 5.263 |
| mdmase_il_snaive | 0.251 |
| rmsse_il_snaive | 1.444 |
| bias_il_snaive | -4.491 |
| mase_all_mean | 2.269 |
| rmsse_all_mean | 1.457 |
| mase_il_mean | 5.241 |
| mdmase_il_mean | 0.304 |
| rmsse_il_mean | 1.364 |
| bias_il_mean | -4.491 |
| mase_all_ses | 2.195 |
| rmsse_all_ses | 1.584 |
| mase_il_ses | 3.511 |
| mdmase_il_ses | 0.342 |
| rmsse_il_ses | 1.152 |
| bias_il_ses | -2.895 |
| mase_all_ets | 1.031 |
| rmsse_all_ets | 0.699 |
| mase_il_ets | 4.248 |
| mdmase_il_ets | 0.299 |
| rmsse_il_ets | 1.176 |
| bias_il_ets | +1.186 |
| mase_all_croston | 2.407 |
| rmsse_all_croston | 1.520 |
| mase_il_croston | 7.107 |
| mdmase_il_croston | 0.369 |
| rmsse_il_croston | 1.775 |
| bias_il_croston | -6.458 |
| mase_all_sba | 2.469 |
| rmsse_all_sba | 1.569 |
| mase_il_sba | 7.138 |
| mdmase_il_sba | 0.356 |
| rmsse_il_sba | 1.783 |
| bias_il_sba | -6.530 |
| mase_all_tsb | 2.355 |
| rmsse_all_tsb | 1.507 |
| mase_il_tsb | 6.188 |
| mdmase_il_tsb | 0.354 |
| rmsse_il_tsb | 1.546 |
| bias_il_tsb | -5.482 |
| best_mase_il | Naive |
| best_mdmase_il | Seasonal naive |
| best_rmsse_il | Naive |
| best_mase_all | Damped ETS (seasonal) |
| best_rmsse_all | Damped ETS (seasonal) |
| d_tsb_sba_rmsse | -0.237 |
| d_tsb_sba_rmsse_ci | -0.237 (95% CI -0.694 to +0.005) |
| d_sba_croston_rmsse | +0.008 |
| d_sba_croston_rmsse_ci | +0.008 (95% CI -0.008 to +0.035) |
| d_zero_sba_mase | +0.747 |
| d_zero_sba_mase_ci | +0.747 (95% CI -0.130 to +2.419) |
| d_zero_sba_rmsse | +0.268 |
| d_zero_sba_rmsse_ci | +0.268 (95% CI -0.011 to +0.702) |
| d_ets_sba_rmsse | -0.607 |
| d_ets_sba_rmsse_ci | -0.607 (95% CI -1.736 to +0.026) |
| d_ets_ses_rmsse_smooth | -0.938 |
| d_ets_ses_rmsse_smooth_ci | -0.938 (95% CI -1.042 to -0.835) |
| zero_best_mase_pct | 34 |
| zero_best_rmsse_pct | 14 |
| runtime_min | 1.2 |
