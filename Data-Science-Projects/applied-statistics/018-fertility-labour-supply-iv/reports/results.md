### Mother characteristics by sex composition of the first two children

| Characteristic | Same sex | Mixed sex | Difference | p-value |
|---|---|---|---|---|
| Age (years) | 30.383 | 30.404 | -0.0212 | 0.11 |
| African American | 0.051 | 0.052 | -0.0012 | 0.16 |
| Hispanic | 0.074 | 0.074 | -0.0001 | 0.92 |
| Other ethnicity | 0.056 | 0.057 | -0.0006 | 0.51 |
| First child a boy | 0.527 | 0.502 | +0.0248 | 0.00 |

### First stage: effect of sibling-sex composition on having a third child

| Instrument set | Instrument | Effect on P(third child) | SE | Robust F |
|---|---|---|---|---|
| Same sex | Same sex | 0.0683 | 0.0019 | 1,290 |
| Two boys, two girls | Two boys | 0.0586 | 0.0026 | 658 |
| Two boys, two girls | Two girls | 0.0785 | 0.0027 | 658 |

_Linear probability model with age, ethnicity indicators and sex of the first child; HC1 standard errors._

### Effect of having a third child on mothers' labour supply

| Outcome | Estimator | Estimate | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Weeks worked in 1979 | OLS | -6.23 | -6.40 | -6.06 |
| Weeks worked in 1979 | 2SLS: same sex | -5.82 | -8.25 | -3.38 |
| Weeks worked in 1979 | 2SLS: two boys, two girls | -5.46 | -7.87 | -3.05 |
| Worked at all in 1979 | OLS | -12.85 | -13.25 | -12.45 |
| Worked at all in 1979 | 2SLS: same sex | -12.98 | -18.58 | -7.38 |
| Worked at all in 1979 | 2SLS: two boys, two girls | -11.90 | -17.44 | -6.35 |

_Weeks worked in weeks; worked at all in percentage points. All models control for age, ethnicity and sex of the first child. Robust standard errors._

### Characteristics of compliers (mothers induced to have a third child by a same-sex pair)

| Characteristic | All mothers | Compliers | Mothers with a third child |
|---|---|---|---|
| Age (years) | 30.393 | 30.725 | 30.825 |
| African American | 0.052 | 0.030 | 0.062 |
| Hispanic | 0.074 | 0.063 | 0.100 |
| First child a boy | 0.514 | 0.579 | 0.509 |

### 2SLS effect of a third child on weeks worked by subgroup (same-sex instrument)

| Subgroup | n | First-stage F | 2SLS weeks | Lower 95% | Upper 95% |
|---|---|---|---|---|---|
| Age 21-29 | 91,849 | 391 | -4.40 | -8.75 | -0.05 |
| Age 30-35 | 162,805 | 898 | -6.48 | -9.42 | -3.53 |
| Non-Hispanic, not African American | 222,797 | 1,206 | -5.76 | -8.28 | -3.23 |
| African American | 13,156 | 35 | -1.59 | -16.24 | 13.07 |
| Hispanic | 18,897 | 64 | -8.31 | -18.87 | 2.25 |

### Key quantities

| Quantity | Value |
|---|---|
| n | 254,654 |
| pct_more | 38.1 |
| mean_weeks | 19.0 |
| pct_worked | 52.8 |
| pct_samesex | 50.6 |
| n_eth_conflict | 7,780 |
| weeks_more | 15.7 |
| weeks_two | 21.1 |
| bal_min_p | 0.00 |
| fs_samesex | 6.8 |
| fs_f | 1,290 |
| fs_boys | 5.9 |
| fs_girls | 7.9 |
| p_more_same | 41.4 |
| p_more_mixed | 34.6 |
| ols_w | -6.23 |
| ols_w_ci | -6.23 (95% CI -6.40 to -6.06) |
| iv_w | -5.82 |
| iv_w_ci | -5.82 (95% CI -8.25 to -3.38) |
| ivtwo_w | -5.46 |
| ivtwo_w_ci | -5.46 (95% CI -7.87 to -3.05) |
| overid_stat_w | 3.86 |
| overid_p_w | 0.05 |
| wald_w | -6.31 |
| ratio_w | 1.1 |
| hausman_p_w | 0.738 |
| ols_lfp | -12.9 |
| ols_lfp_ci | -12.9 (95% CI -13.2 to -12.5) |
| iv_lfp | -13.0 |
| iv_lfp_ci | -13.0 (95% CI -18.6 to -7.4) |
| ivtwo_lfp | -11.9 |
| ivtwo_lfp_ci | -11.9 (95% CI -17.4 to -6.4) |
| overid_stat_lfp | 6.90 |
| overid_p_lfp | 0.01 |
| wald_lfp | -13.8 |
| ratio_lfp | 1.0 |
| hausman_p_lfp | 0.964 |
| iv_boys | -8.61 |
| iv_boys_ci | -8.61 (95% CI -12.57 to -4.65) |
| iv_girls | -3.61 |
| iv_girls_ci | -3.61 (95% CI -6.65 to -0.57) |
| ar_bounded | bounded |
| complier_share | 6.8 |
| complier_age | 30.7 |
| treated_age | 30.8 |
| all_age | 30.4 |
| complier_afam | 3.0 |
| treated_afam | 6.2 |
| het_young | -4.40 |
| het_old | -6.48 |
| het_afam | -1.59 |
| het_afam_f | 35 |
| runtime_min | 0.3 |
