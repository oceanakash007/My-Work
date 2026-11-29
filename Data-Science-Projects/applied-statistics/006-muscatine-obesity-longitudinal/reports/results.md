### Missing-data patterns across the three surveys (O observed, - missing)

| Pattern | Children | Share |
|---|---|---|
| O O O | 1770 | 36.4% |
| O - - | 756 | 15.6% |
| - O O | 645 | 13.3% |
| O O - | 631 | 13.0% |
| - - O | 500 | 10.3% |
| - O - | 370 | 7.6% |
| O - O | 184 | 3.8% |

### Does earlier obesity predict missing the next survey? Logistic regression adjusted for sex and age

| Survey | Children observed at previous survey | Missing at this survey | OR for missing if obese before | Lower 95% | Upper 95% | p |
|---|---|---|---|---|---|---|
| 2 | 3341 | 28.1% | 1.09 | 0.90 | 1.31 | 0.385 |
| 3 | 3416 | 29.3% | 1.24 | 1.03 | 1.48 | 0.020 |

### Log-odds coefficients (robust or model-based SE): marginal GEE models and the random-intercept logistic model

| Term | GEE independence | GEE exchangeable | GEE AR(1) | GLMM (subject-specific) | Ratio GEE/GLMM |
|---|---|---|---|---|---|
| Intercept (boys, age 12) | -1.213 (0.055) | -1.212 (0.051) | -1.206 (0.051) | -2.986 (0.154) | 0.41 |
| Female | 0.096 (0.077) | 0.117 (0.071) | 0.105 (0.071) | 0.271 (0.165) | 0.43 |
| Age (per 2 years from 12) | 0.065 (0.031) | 0.076 (0.027) | 0.083 (0.027) | 0.178 (0.058) | 0.43 |
| Age squared | -0.073 (0.016) | -0.071 (0.014) | -0.072 (0.014) | -0.162 (0.029) | 0.44 |
| Female x age | -0.009 (0.043) | 0.014 (0.037) | 0.005 (0.037) | 0.041 (0.081) | 0.34 |
| Female x age squared | 0.015 (0.023) | 0.017 (0.019) | 0.014 (0.019) | 0.036 (0.041) | 0.46 |

_GLMM random-intercept SD 3.62; the approximate theoretical ratio of marginal to subject-specific coefficients is 0.43._

### Prevalence of obesity by age and sex: observed and model-based

| Sex | Age | Observed | GEE (available data) | Lower 95% | Upper 95% | GEE (complete cases) | GLMM population-averaged | GLMM typical child (b = 0) |
|---|---|---|---|---|---|---|---|---|
| Boys | 6 | 7.9% | 11.1% | 8.8% | 13.9% | 12.2% | 10.9% | 0.7% |
| Boys | 8 | 17.1% | 16.1% | 14.2% | 18.2% | 16.9% | 16.1% | 1.8% |
| Boys | 10 | 21.0% | 20.4% | 18.8% | 22.2% | 20.6% | 20.5% | 3.5% |
| Boys | 12 | 23.6% | 22.9% | 21.2% | 24.7% | 22.6% | 22.9% | 4.8% |
| Boys | 14 | 21.1% | 23.0% | 21.3% | 24.9% | 22.2% | 23.1% | 4.9% |
| Boys | 16 | 20.3% | 20.7% | 18.3% | 23.2% | 19.7% | 20.8% | 3.6% |
| Boys | 18 | 18.2% | 16.5% | 13.1% | 20.4% | 15.6% | 16.6% | 2.0% |
| Girls | 6 | 14.0% | 13.5% | 10.8% | 16.8% | 11.7% | 13.2% | 1.1% |
| Girls | 8 | 16.8% | 18.3% | 16.2% | 20.6% | 16.0% | 18.2% | 2.5% |
| Girls | 10 | 24.8% | 22.5% | 20.7% | 24.3% | 19.7% | 22.4% | 4.5% |
| Girls | 12 | 25.0% | 25.1% | 23.3% | 27.0% | 22.1% | 25.0% | 6.2% |
| Girls | 14 | 22.4% | 25.7% | 23.9% | 27.7% | 22.6% | 25.8% | 6.8% |
| Girls | 16 | 23.1% | 24.4% | 22.0% | 26.9% | 21.1% | 24.5% | 5.8% |
| Girls | 18 | 20.9% | 21.1% | 17.5% | 25.3% | 18.1% | 21.4% | 3.9% |

### Key quantities

| Quantity | Value |
|---|---|
| n_children | 4,856 |
| n_obs | 9,856 |
| pct_missing | 32.3 |
| prev_obs | 21.4 |
| pct_complete | 36.4 |
| miss_or_t2 | 1.09 |
| miss_or_t2_ci | 1.09 (95% CI 0.90 to 1.31) |
| miss_or_t3 | 1.24 |
| miss_or_t3_ci | 1.24 (95% CI 1.03 to 1.48) |
| gee_exch_corr | 0.54 |
| ar1_corr | 0.58 |
| sigma | 3.62 |
| sigma_ci | 3.62 (95% CI 3.31 to 3.93) |
| icc_latent | 0.80 |
| attenuation_theory | 0.43 |
| ratio_female | 0.43 |
| ratio_age | 0.43 |
| or_female_gee | 1.12 |
| or_female_gee_ci | 1.12 (95% CI 0.98 to 1.29) |
| or_female_glmm | 1.31 |
| or_female_glmm_ci | 1.31 (95% CI 0.95 to 1.81) |
| wald_sex_age_chi2 | 1.0 |
| wald_sex_age_p | 0.619 |
| n_cc_children | 1,770 |
| prev_M_6 | 11.1 |
| cond_M_6 | 0.7 |
| prevcc_M_6 | 12.2 |
| prev_M_12 | 22.9 |
| cond_M_12 | 4.8 |
| prevcc_M_12 | 22.6 |
| prev_M_18 | 16.5 |
| cond_M_18 | 2.0 |
| prevcc_M_18 | 15.6 |
| prev_F_6 | 13.5 |
| cond_F_6 | 1.1 |
| prevcc_F_6 | 11.7 |
| prev_F_12 | 25.1 |
| cond_F_12 | 6.2 |
| prevcc_F_12 | 22.1 |
| prev_F_18 | 21.1 |
| cond_F_18 | 3.9 |
| prevcc_F_18 | 18.1 |
| runtime_min | 0.2 |
| glmm_loglik | -4342.3 |
