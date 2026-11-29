### Earnings ten years after entry: between- and within-institution variation by institution type

| Institution type | Institutions | Median earnings ($) | Median cohort size | Between SD (log) | Within SD (log) | Single-year reliability | Noise share of within variance |
|---|---|---|---|---|---|---|---|
| Less than two-year | 2,582 | 24,200 | 405 | 0.280 | 0.085 | 0.91 | 61% |
| Two-year | 1,579 | 30,900 | 1,216 | 0.205 | 0.061 | 0.92 | 46% |
| Four-year | 2,088 | 41,800 | 1,007 | 0.255 | 0.053 | 0.96 | 78% |

_Log median earnings after removing year means. Reliability = between / (between + within) variance. Noise share from regressing within-institution squared deviations on 1 / cohort size, evaluated at the median cohort._

### Predicting 2014 institution earnings (relative to the year mean) from earlier years (4,908 institutions)

| Predictor | MAE (log) | Lower 95% | Upper 95% | MAE, cohorts < 100 | MAE, cohorts >= 100 | Correlation |
|---|---|---|---|---|---|---|
| Last year only | 0.0358 | 0.0347 | 0.0372 | 0.1133 | 0.0355 | 0.988 |
| Mean of all training years | 0.0567 | 0.0552 | 0.0582 | 0.1237 | 0.0564 | 0.973 |
| Empirical Bayes (noise-weighted, shrunk) | 0.0535 | 0.0521 | 0.0549 | 0.1177 | 0.0532 | 0.976 |
| Last year shrunk towards own mean | 0.0431 | 0.0418 | 0.0444 | 0.1213 | 0.0427 | 0.982 |
| Institution-type mean | 0.1871 | 0.1826 | 0.1911 | 0.3565 | 0.1864 | 0.695 |

### Key quantities

| Quantity | Value |
|---|---|
| n_raw | 48,445 |
| n | 31,190 |
| n_inst | 6,249 |
| years | 2007, 2009, 2011, 2012, 2013, 2014 |
| median_n | 805 |
| n_level_changed | 26 |
| pct_small | 4 |
| min_n | 53 |
| icc_lt | 0.91 |
| med_lt | 24,200 |
| bsd_lt | 28 |
| icc_two | 0.92 |
| med_two | 30,900 |
| bsd_two | 21 |
| icc_four | 0.96 |
| med_four | 41,800 |
| bsd_four | 25 |
| icc_all | 0.96 |
| noise_a | 0.0014 |
| noise_b | 1.46 |
| sd_small | 18 |
| sd_large | 5 |
| rank_corr_min | 0.97 |
| rank_corr_max | 0.99 |
| top_decile_stay | 93 |
| pct_small_extreme | 3 |
| pct_small_all | 1 |
| mae_last | 0.036 |
| mae_mean | 0.057 |
| mae_eb | 0.053 |
| mae_shrunk | 0.043 |
| mae_type | 0.187 |
| mae_last_small | 0.113 |
| mae_shrunk_small | 0.121 |
| mae_mean_small | 0.124 |
| n_small_pred | 19 |
| n_pred | 4,908 |
| shrink_median | 0.99 |
| icc_emp | 0.91 |
| runtime_min | 0.0 |
