### Characteristics of insured and uninsured married adults aged 26-59 (survey-weighted means)

| Group | Variable | Insured | Uninsured | Difference | SE |
|---|---|---|---|---|---|
| Husbands | Health index (1-5) | 4.01 | 3.70 | 0.31 | 0.03 |
| Husbands | Non-white | 0.16 | 0.17 | -0.01 | 0.01 |
| Husbands | Age (years) | 43.98 | 41.26 | 2.71 | 0.29 |
| Husbands | Education (years) | 14.31 | 11.56 | 2.74 | 0.11 |
| Husbands | Family size | 3.50 | 3.98 | -0.47 | 0.05 |
| Husbands | Employed | 0.92 | 0.85 | 0.07 | 0.01 |
| Husbands | Family income (US$) | 106,467 | 45,656 | 60,810 | 1,347 |
| Wives | Health index (1-5) | 4.02 | 3.62 | 0.39 | 0.03 |
| Wives | Non-white | 0.15 | 0.17 | -0.02 | 0.01 |
| Wives | Age (years) | 42.24 | 39.62 | 2.62 | 0.30 |
| Wives | Education (years) | 14.44 | 11.80 | 2.64 | 0.11 |
| Wives | Family size | 3.49 | 3.93 | -0.43 | 0.05 |
| Wives | Employed | 0.77 | 0.56 | 0.21 | 0.02 |
| Wives | Family income (US$) | 106,212 | 46,385 | 59,827 | 1,389 |

_Standard errors use Kish effective sample sizes. The health index runs from 1 (poor) to 5 (excellent)._

### Difference in mean health index, insured minus uninsured

| Group | Estimator | Estimate | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Husbands | Unadjusted | 0.313 | 0.249 | 0.383 |
| Husbands | Regression adjustment | -0.036 | -0.110 | 0.040 |
| Husbands | Inverse probability weighting | 0.072 | -0.039 | 0.177 |
| Husbands | Augmented IPW (doubly robust) | 0.031 | -0.074 | 0.132 |
| Husbands | Entropy balancing | 0.018 | -0.083 | 0.107 |
| Wives | Unadjusted | 0.394 | 0.322 | 0.460 |
| Wives | Regression adjustment | 0.052 | -0.019 | 0.121 |
| Wives | Inverse probability weighting | 0.140 | 0.015 | 0.264 |
| Wives | Augmented IPW (doubly robust) | 0.127 | 0.006 | 0.238 |
| Wives | Entropy balancing | 0.130 | -0.011 | 0.233 |

_Survey-weighted. Adjusted estimators use non-white, age (years), education (years), family size, employed, log family income. Percentile bootstrap (300 resamples)._

### Coefficient stability (Oster 2019) with R2max = 1.3 x controlled R2

| Group | Uncontrolled | R2 uncontrolled | Controlled | R2 controlled | Bias-adjusted (delta = 1) | Delta for zero effect |
|---|---|---|---|---|---|---|
| Husbands | 0.313 | 0.013 | -0.036 | 0.147 | -0.151 | -0.31 |
| Wives | 0.394 | 0.019 | 0.052 | 0.121 | -0.069 | 0.43 |

### Doubly robust estimates by family income

| Group | Subgroup | n | Uninsured (%) | AIPW estimate | Lower 95% | Upper 95% |
|---|---|---|---|---|---|---|
| Husbands | Family income below $50,000 | 2,465 | 41 | 0.016 | -0.095 | 0.103 |
| Husbands | Family income $50,000 or more | 6,930 | 6 | 0.012 | -0.092 | 0.147 |
| Wives | Family income below $50,000 | 2,465 | 37 | 0.072 | -0.029 | 0.183 |
| Wives | Family income $50,000 or more | 6,930 | 5 | 0.118 | -0.017 | 0.250 |

### Key quantities

| Quantity | Value |
|---|---|
| n | 18,790 |
| pct_insured | 87.1 |
| n_income_levels | 8 |
| pct_top_income | 34 |
| top_income | 167,845 |
| n_husbands | 9,395 |
| n_wives | 9,395 |
| gap_husbands | 0.31 |
| edu_gap_husbands | 2.7 |
| inc_gap_husbands | 61 |
| empl_gap_husbands | 7 |
| gap_wives | 0.39 |
| edu_gap_wives | 2.6 |
| inc_gap_wives | 60 |
| empl_gap_wives | 21 |
| unadj_husbands | 0.313 |
| unadj_husbands_ci | 0.313 (95% CI 0.249 to 0.383) |
| reg_husbands | -0.036 |
| reg_husbands_ci | -0.036 (95% CI -0.110 to 0.040) |
| ipw_husbands | 0.072 |
| ipw_husbands_ci | 0.072 (95% CI -0.039 to 0.177) |
| aipw_husbands | 0.031 |
| aipw_husbands_ci | 0.031 (95% CI -0.074 to 0.132) |
| eb_husbands | 0.018 |
| eb_husbands_ci | 0.018 (95% CI -0.083 to 0.107) |
| ps_min_husbands | 0.064 |
| ps_pct_low_husbands | 1.1 |
| ps_clipped_husbands | 2.8 |
| unadj_wives | 0.394 |
| unadj_wives_ci | 0.394 (95% CI 0.322 to 0.460) |
| reg_wives | 0.052 |
| reg_wives_ci | 0.052 (95% CI -0.019 to 0.121) |
| ipw_wives | 0.140 |
| ipw_wives_ci | 0.140 (95% CI 0.015 to 0.264) |
| aipw_wives | 0.127 |
| aipw_wives_ci | 0.127 (95% CI 0.006 to 0.238) |
| eb_wives | 0.130 |
| eb_wives_ci | 0.130 (95% CI -0.011 to 0.233) |
| ps_min_wives | 0.057 |
| ps_pct_low_wives | 0.9 |
| ps_clipped_wives | 2.5 |
| max_smd_before | 1.42 |
| max_smd_after | 0.142 |
| pct_explained_husbands | 90 |
| pct_explained_wives | 68 |
| oster_star_husbands | -0.151 |
| oster_delta_husbands | -0.31 |
| r2_long_husbands | 0.147 |
| oster_star_wives | -0.069 |
| oster_delta_wives | 0.43 |
| r2_long_wives | 0.121 |
| good_husbands | 5.1 |
| good_husbands_ci | 5.1 (95% CI -0.1 to 10.8) |
| good_base_husbands | 55 |
| good_wives | 9.6 |
| good_wives_ci | 9.6 (95% CI 3.2 to 17.0) |
| good_base_wives | 52 |
| het_low_husbands | 0.016 |
| het_low_husbands_ci | 0.016 (95% CI -0.095 to 0.103) |
| unins_low_husbands | 41 |
| het_high_husbands | 0.012 |
| het_high_husbands_ci | 0.012 (95% CI -0.092 to 0.147) |
| unins_high_husbands | 6 |
| het_low_wives | 0.072 |
| het_low_wives_ci | 0.072 (95% CI -0.029 to 0.183) |
| unins_low_wives | 37 |
| het_high_wives | 0.118 |
| het_high_wives_ci | 0.118 (95% CI -0.017 to 0.250) |
| unins_high_wives | 5 |
| runtime_min | 0.6 |
