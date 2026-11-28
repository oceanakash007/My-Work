### Effect of being covered by the husband's health insurance on the wife's weekly hours

| Model | Effect of spousal coverage (hours/week) | Lower 95% | Upper 95% | Notes |
|---|---|---|---|---|
| Difference in means | -5.12 | -5.60 | -4.63 |  |
| OLS with controls | -4.92 | -5.39 | -4.44 |  |
| Weighted OLS (survey weights) | -5.19 | -5.74 | -4.65 |  |
| Tobit (average effect on hours) | -5.06 | -5.67 | -4.44 | latent coefficient -6.33 |
| 2SLS (instrument: husband insured through own job) | -1.68 | -2.32 | -1.04 | first-stage F = 35,705 |

_Controls: race, Hispanic, education, potential experience (quadratic), children under 6 and 6-18, husband's income, region. Robust SEs; Tobit SE from a bootstrap._

### OLS effect of spousal coverage on weekly hours by family structure

| Family structure | n | Mean hours | Effect on hours | Lower 95% | Upper 95% | Effect on working (pp) |
|---|---|---|---|---|---|---|
| No children | 10,188 | 26.2 | -6.00 | -6.67 | -5.32 | -11.3 |
| Children 6-18 only | 6,378 | 27.7 | -3.29 | -4.17 | -2.41 | -3.6 |
| Child under 6 | 5,706 | 22.1 | -4.14 | -5.17 | -3.12 | -5.4 |

### Key quantities

| Quantity | Value |
|---|---|
| n | 22,272 |
| pct_zero | 30 |
| mean_hours | 25.6 |
| pct_hhi | 50 |
| pct_hhi2 | 61 |
| hours_hhi | 23.0 |
| hours_nohhi | 28.1 |
| work_hhi | 66 |
| work_nohhi | 74 |
| pct_hhi_given_hhi2 | 81 |
| pct_hhi_given_nohhi2 | 0 |
| ext | -7.9 |
| ext_ci | -7.9 (95% CI -9.0 to -6.7) |
| int | -2.9 |
| int_ci | -2.9 (95% CI -3.2 to -2.5) |
| tobit_latent | -6.33 |
| tobit_converged | yes |
| fs_coef | 78.6 |
| fs_f | 35,705 |
| hausman_p | 1.3e-53 |
| cf_v_t | -14.4 |
| cf_ame | -1.7 |
| raw | -5.1 |
| raw_ci | -5.1 (95% CI -5.6 to -4.6) |
| ols | -4.9 |
| ols_ci | -4.9 (95% CI -5.4 to -4.4) |
| wls | -5.2 |
| wls_ci | -5.2 (95% CI -5.7 to -4.6) |
| tobit | -5.1 |
| tobit_ci | -5.1 (95% CI -5.7 to -4.4) |
| iv | -1.7 |
| iv_ci | -1.7 (95% CI -2.3 to -1.0) |
| het_none | -6.0 |
| het_older | -3.3 |
| het_young | -4.1 |
| runtime_min | 2.8 |
