### Rate ratio five years after the intervention year under four model specifications

| Specification | Disease | Rate ratio at 5 years | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Full period, linear trend | Measles | 0.166 | 0.144 | 0.192 |
| Full period, linear trend | Polio | 0.036 | 0.030 | 0.044 |
| Full period, linear trend | Pertussis | 0.370 | 0.231 | 0.592 |
| Full period, quadratic trend | Measles | 0.175 | 0.141 | 0.219 |
| Full period, quadratic trend | Polio | 0.010 | 0.007 | 0.013 |
| Full period, quadratic trend | Pertussis | 0.297 | 0.139 | 0.632 |
| +/-12 years, linear trend | Measles | 0.219 | 0.176 | 0.272 |
| +/-12 years, linear trend | Polio | 0.019 | 0.016 | 0.024 |
| +/-12 years, linear trend | Pertussis | 0.450 | 0.172 | 1.183 |
| +/-12 years, quadratic trend | Measles | 0.051 | 0.019 | 0.135 |
| +/-12 years, quadratic trend | Polio | 0.090 | 0.046 | 0.173 |
| +/-12 years, quadratic trend | Pertussis | 0.000 | 0.000 | 0.000 |

_A specification passes the negative control if the pertussis interval includes 1._

### Rate ratios (observed vs projected without the intervention), primary specification: +/-12 years, linear trend

| Disease | Intervention year | Years after | Rate ratio | Lower 95% | Upper 95% |
|---|---|---|---|---|---|
| Measles | 1963 | 2 | 0.340 | 0.284 | 0.408 |
| Measles | 1963 | 5 | 0.219 | 0.176 | 0.272 |
| Measles | 1963 | 10 | 0.105 | 0.072 | 0.153 |
| Polio | 1955 | 2 | 0.109 | 0.089 | 0.134 |
| Polio | 1955 | 5 | 0.019 | 0.016 | 0.024 |
| Polio | 1955 | 10 | 0.001 | 0.001 | 0.001 |
| Pertussis | 1963 | 2 | 0.781 | 0.228 | 2.681 |
| Pertussis | 1963 | 5 | 0.450 | 0.172 | 1.183 |
| Pertussis | 1963 | 10 | 0.180 | 0.075 | 0.432 |

_Negative binomial models with state fixed effects, exposure = population x weeks reported / 52, two-year phase-in excluded, standard errors clustered by state. Polio is a positive control (vaccine licensed 1955); pertussis at 1963 is a negative control._

### Key quantities

| Quantity | Value |
|---|---|
| primary_spec | plus or minus 12 years, linear trend |
| n_passing | 1 |
| neg_fl | 0.37 |
| neg_fl_ci | 0.37 (95% CI 0.23 to 0.59) |
| neg_fq | 0.30 |
| neg_fq_ci | 0.30 (95% CI 0.14 to 0.63) |
| neg_wl | 0.45 |
| neg_wl_ci | 0.45 (95% CI 0.17 to 1.18) |
| neg_wq | 0.00 |
| neg_wq_ci | 0.00 (95% CI 0.00 to 0.00) |
| window_years | 12 |
| rr_measles_2 | 0.34 |
| rr_measles_2_ci | 0.34 (95% CI 0.28 to 0.41) |
| rr_measles_5 | 0.22 |
| rr_measles_5_ci | 0.22 (95% CI 0.18 to 0.27) |
| rr_measles_10 | 0.10 |
| rr_measles_10_ci | 0.10 (95% CI 0.07 to 0.15) |
| n_measles | 2,572 |
| states_measles | 51 |
| alpha_measles | 0.86 |
| pre_trend_measles | 0.67 |
| rr_polio_2 | 0.11 |
| rr_polio_2_ci | 0.11 (95% CI 0.09 to 0.13) |
| rr_polio_5 | 0.02 |
| rr_polio_5_ci | 0.02 (95% CI 0.02 to 0.02) |
| rr_polio_10 | 0.00 |
| rr_polio_10_ci | 0.00 (95% CI 0.00 to 0.00) |
| n_polio | 1,816 |
| states_polio | 51 |
| alpha_polio | 0.48 |
| pre_trend_polio | 4.10 |
| rr_pertussis_2 | 0.78 |
| rr_pertussis_2_ci | 0.78 (95% CI 0.23 to 2.68) |
| rr_pertussis_5 | 0.45 |
| rr_pertussis_5_ci | 0.45 (95% CI 0.17 to 1.18) |
| rr_pertussis_10 | 0.18 |
| rr_pertussis_10_ci | 0.18 (95% CI 0.07 to 0.43) |
| n_pertussis | 1,012 |
| states_pertussis | 50 |
| alpha_pertussis | 0.19 |
| pre_trend_pertussis | 0.77 |
| averted_millions | 1.5 |
| averted_millions_ci | 1.5 (95% CI 0.9 to 2.0) |
| observed_post_thousands | 572 |
| cf_post_millions | 2.0 |
| averted_from | 1965 |
| averted_to | 1969 |
| n_boot | 200 |
| pre_rate_mean | 319 |
| late_rate_mean | 13.6 |
| runtime_min | 0.4 |
