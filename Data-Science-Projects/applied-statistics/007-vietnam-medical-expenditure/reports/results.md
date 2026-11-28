### Characteristics of 27,765 individuals in 194 communes

| Variable | Value |
|---|---|
| Pharmacy visits, mean (variance) | 0.51 (1.73) |
| Zero visits | 74.4% |
| Health insurance | 16.3% |
| Illnesses, mean | 0.62 |
| Illness days, mean | 2.8 |
| Age, years, median (IQR) | 23 (12-41) |
| Female | 48.9% |
| Married | 39.9% |
| Education level, mean | 3.39 |

### Incidence rate ratios (95% CI) for pharmacy visits under five models

| Covariate | Poisson, naive SE | Poisson, cluster SE | Negative binomial | Commune fixed effects | Random intercept (point) |
|---|---|---|---|---|---|
| Health insurance | 0.78 (0.74-0.82) | 0.78 (0.69-0.87) | 0.80 (0.71-0.91) | 0.85 (0.77-0.93) | 0.84 |
| Illnesses in past year (per 1) | 1.75 (1.73-1.77) | 1.75 (1.66-1.85) | 2.75 (2.53-2.99) | 1.78 (1.71-1.86) | 1.78 |
| Injured | 1.18 (1.02-1.37) | 1.18 (0.77-1.82) | 1.57 (1.01-2.44) | 1.15 (0.75-1.78) | 1.16 |
| Illness days (per 10) | 1.52 (1.49-1.56) | 1.52 (1.42-1.64) | 1.78 (1.63-1.94) | 1.58 (1.48-1.68) | 1.58 |
| Limited-activity days (per 10) | 1.09 (0.99-1.21) | 1.09 (0.75-1.59) | 1.20 (0.84-1.70) | 1.21 (0.83-1.77) | 1.20 |
| Log household expenditure | 1.08 (1.05-1.11) | 1.08 (0.99-1.18) | 1.09 (0.99-1.20) | 0.89 (0.83-0.97) | 0.90 |
| Age (per 10 years from 40) | 1.02 (1.01-1.03) | 1.02 (1.00-1.05) | 1.04 (1.02-1.06) | 1.01 (0.99-1.03) | 1.01 |
| Age squared | 1.00 (0.99-1.00) | 1.00 (0.99-1.01) | 1.00 (0.99-1.01) | 1.00 (0.99-1.01) | 1.00 |
| Female | 0.92 (0.89-0.96) | 0.92 (0.87-0.98) | 0.90 (0.84-0.95) | 0.91 (0.86-0.97) | 0.91 |
| Married | 1.10 (1.05-1.15) | 1.10 (0.99-1.22) | 1.13 (1.03-1.23) | 1.14 (1.04-1.24) | 1.14 |
| Education level (per 1) | 0.95 (0.94-0.96) | 0.95 (0.92-0.98) | 0.96 (0.94-0.99) | 0.97 (0.95-1.00) | 0.97 |

_Cluster-robust intervals are clustered by commune. Random-intercept estimates are shown as point estimates; their purpose here is the commune variance._

### Within- and between-commune incidence rate ratios (correlated random effects / Mundlak)

| Covariate | Within-commune IRR | W lower | W upper | Between-commune IRR | B lower | B upper | p (within = between) |
|---|---|---|---|---|---|---|---|
| Health insurance | 0.82 | 0.74 | 0.91 | 0.48 | 0.22 | 1.05 | 0.186 |
| Log household expenditure | 0.89 | 0.82 | 0.97 | 1.42 | 1.20 | 1.68 | <0.001 |
| Illnesses in past year (per 1) | 1.72 | 1.63 | 1.81 | 2.37 | 1.87 | 3.00 | 0.008 |
| Education level (per 1) | 0.97 | 0.95 | 1.00 | 0.94 | 0.84 | 1.06 | 0.631 |

### Observed and expected frequencies of pharmacy visit counts

| Visits | Observed | Poisson expected | NB expected |
|---|---|---|---|
| 0 | 20,668 | 18,545 | 21,127 |
| 1 | 3,829 | 6,449 | 3,663 |
| 2 | 1,716 | 1,767 | 1,171 |
| 3 | 777 | 560 | 542 |
| 4 | 359 | 216 | 309 |
| 5 | 174 | 97 | 197 |
| 6+ | 242 | 131 | 756 |

### Key quantities

| Quantity | Value |
|---|---|
| n | 27,765 |
| n_communes | 194 |
| median_commune_size | 147 |
| pct_zero | 74.4 |
| mean_y | 0.51 |
| var_y | 1.73 |
| pct_insured | 16.3 |
| lnhhexp_min | 0.05 |
| od_alpha | 1.32 |
| od_t | 9.3 |
| nb_alpha | 1.53 |
| ri_sigma | 0.62 |
| ri_ratio_iqr | 2.31 |
| se_ratio_median | 2.96 |
| se_ratio_max | 4.41 |
| se_ratio_insurance | 2.36 |
| se_ratio_lnhhexp | 3.39 |
| irr_ins_pool | 0.78 |
| irr_ins_pool_ci | 0.78 (95% CI 0.69 to 0.87) |
| irr_ins_nb | 0.80 |
| irr_ins_nb_ci | 0.80 (95% CI 0.71 to 0.91) |
| irr_ins_fe | 0.85 |
| irr_ins_fe_ci | 0.85 (95% CI 0.77 to 0.93) |
| irr_ins_ri | 0.84 |
| irr_hhexp_pool | 1.08 |
| irr_hhexp_pool_ci | 1.08 (95% CI 0.99 to 1.18) |
| irr_hhexp_nb | 1.09 |
| irr_hhexp_nb_ci | 1.09 (95% CI 0.99 to 1.20) |
| irr_hhexp_fe | 0.89 |
| irr_hhexp_fe_ci | 0.89 (95% CI 0.83 to 0.97) |
| irr_hhexp_ri | 0.90 |
| irr_ill_pool | 1.75 |
| irr_ill_pool_ci | 1.75 (95% CI 1.66 to 1.85) |
| irr_ill_nb | 2.75 |
| irr_ill_nb_ci | 2.75 (95% CI 2.53 to 2.99) |
| irr_ill_fe | 1.78 |
| irr_ill_fe_ci | 1.78 (95% CI 1.71 to 1.86) |
| irr_ill_ri | 1.78 |
| irr_educ_pool | 0.95 |
| irr_educ_pool_ci | 0.95 (95% CI 0.92 to 0.98) |
| irr_educ_nb | 0.96 |
| irr_educ_nb_ci | 0.96 (95% CI 0.94 to 0.99) |
| irr_educ_fe | 0.97 |
| irr_educ_fe_ci | 0.97 (95% CI 0.95 to 1.00) |
| irr_educ_ri | 0.97 |
| irr_female_pool | 0.92 |
| irr_female_pool_ci | 0.92 (95% CI 0.87 to 0.98) |
| irr_female_nb | 0.90 |
| irr_female_nb_ci | 0.90 (95% CI 0.84 to 0.95) |
| irr_female_fe | 0.91 |
| irr_female_fe_ci | 0.91 (95% CI 0.86 to 0.97) |
| irr_female_ri | 0.91 |
| within_ins | 0.82 |
| within_ins_ci | 0.82 (95% CI 0.74 to 0.91) |
| between_ins | 0.48 |
| between_ins_ci | 0.48 (95% CI 0.22 to 1.05) |
| p_wb_ins | 0.186 |
| within_hhexp | 0.89 |
| within_hhexp_ci | 0.89 (95% CI 0.82 to 0.97) |
| between_hhexp | 1.42 |
| between_hhexp_ci | 1.42 (95% CI 1.20 to 1.68) |
| p_wb_hhexp | 0.000 |
| within_ill | 1.72 |
| within_ill_ci | 1.72 (95% CI 1.63 to 1.81) |
| between_ill | 2.37 |
| between_ill_ci | 2.37 (95% CI 1.87 to 3.00) |
| p_wb_ill | 0.008 |
| within_educ | 0.97 |
| within_educ_ci | 0.97 (95% CI 0.95 to 1.00) |
| between_educ | 0.94 |
| between_educ_ci | 0.94 (95% CI 0.84 to 1.06) |
| p_wb_educ | 0.631 |
| obs_zero | 20,668 |
| pois_zero | 18,545 |
| nb_zero | 21,127 |
| aic_pois | 50,572 |
| aic_nb | 43,081 |
| runtime_min | 0.3 |
