### Characteristics by free light chain (FLC) group

| Characteristic | FLC deciles 1-9 | FLC top decile | All |
|---|---|---|---|
| People | 7,107 | 767 | 7,874 |
| Age, median (IQR) | 62 (55-70) | 73 (64-82) | 63 (55-72) |
| Male | 44.2% | 49.7% | 44.8% |
| FLC kappa+lambda mg/l, median (IQR) | 2.67 (2.15-3.27) | 5.81 (5.12-7.23) | 2.79 (2.21-3.56) |
| Creatinine mg/dl, median (IQR) | 1.00 (0.90-1.20) | 1.25 (1.00-1.60) | 1.00 (0.90-1.20) |
| Creatinine missing | 17.8% | 11.3% | 17.1% |
| MGUS | 1.6% | 0.0% | 1.5% |
| Deaths | 1,683 (23.7%) | 486 (63.4%) | 2,169 (27.5%) |

### Hazard ratios for death, pooled over 10 imputations of creatinine

| Exposure | Adjustment | HR | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Top FLC decile vs deciles 1-9 | Age, sex | 2.13 | 1.91 | 2.36 |
| Top FLC decile vs deciles 1-9 | + creatinine | 1.95 | 1.74 | 2.18 |
| Top FLC decile vs deciles 1-9 | + creatinine, MGUS | 1.95 | 1.74 | 2.18 |
| Per doubling of FLC | Age, sex | 1.81 | 1.68 | 1.94 |
| Per doubling of FLC | + creatinine | 1.73 | 1.60 | 1.87 |
| Per doubling of FLC | + creatinine, MGUS | 1.74 | 1.60 | 1.88 |

_All models include a natural cubic spline in age and sex._

### Hazard ratio for the top FLC decile by period of follow-up (fully adjusted, pooled)

| Period | Deaths | HR | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Years 0-2 | 439 | 2.67 | 2.13 | 3.35 |
| Years 2-5 | 496 | 1.88 | 1.50 | 2.35 |
| Years 5-15 | 1234 | 1.73 | 1.46 | 2.04 |

### Cause-specific hazard ratios for the top FLC decile (fully adjusted, pooled)

| Cause of death | Deaths | HR | Lower 95% | Upper 95% | p | Holm p |
|---|---|---|---|---|---|---|
| Circulatory | 745 | 1.90 | 1.58 | 2.29 | <0.001 | <0.001 |
| Neoplasms | 567 | 1.85 | 1.46 | 2.36 | <0.001 | <0.001 |
| Respiratory | 245 | 1.89 | 1.34 | 2.67 | <0.001 | <0.001 |
| Other | 612 | 2.14 | 1.74 | 2.63 | <0.001 | <0.001 |

### Ten-fold cross-validated prediction of 10-year mortality

| Model | Uno C (10 y) | Brier (10 y) | O/E (10 y) |
|---|---|---|---|
| Age, sex, creatinine, MGUS | 0.787 | 0.1262 | 1.018 |
| + FLC (spline) | 0.798 | 0.1225 | 1.018 |

_Change in Uno C +0.0113 (95% CI +0.0085 to +0.0144); 500 bootstrap resamples of cross-validated predictions._

### Key quantities

| Quantity | Value |
|---|---|
| n | 7,874 |
| deaths | 2,169 |
| creat_missing_pct | 17.1 |
| median_fu_years | 11.8 |
| n_mgus | 115 |
| top_decile_cut | 4.72 |
| corr_flc_creat | 0.38 |
| hr_top_a | 2.13 |
| hr_top_a_ci | 2.13 (95% CI 1.91 to 2.36) |
| hr_top_b | 1.95 |
| hr_top_b_ci | 1.95 (95% CI 1.74 to 2.18) |
| hr_top_c | 1.95 |
| hr_top_c_ci | 1.95 (95% CI 1.74 to 2.18) |
| hr_dbl_a | 1.81 |
| hr_dbl_a_ci | 1.81 (95% CI 1.68 to 1.94) |
| hr_dbl_b | 1.73 |
| hr_dbl_b_ci | 1.73 (95% CI 1.60 to 1.87) |
| hr_dbl_c | 1.74 |
| hr_dbl_c_ci | 1.74 (95% CI 1.60 to 1.88) |
| hr_p90_vs_median | 1.54 |
| hr_p90_vs_median_ci | 1.54 (95% CI 1.44 to 1.64) |
| hr_p10_vs_median | 0.77 |
| hr_p10_vs_median_ci | 0.77 (95% CI 0.72 to 0.83) |
| median_flc | 2.79 |
| nonlin_chi2 | 31.8 |
| nonlin_df | 2 |
| nonlin_p | 0.000 |
| n_complete | 6,524 |
| hr_period_0_2 | 2.67 |
| hr_period_0_2_ci | 2.67 (95% CI 2.13 to 3.35) |
| hr_period_2_5 | 1.88 |
| hr_period_2_5_ci | 1.88 (95% CI 1.50 to 2.35) |
| hr_period_5_15 | 1.73 |
| hr_period_5_15_ci | 1.73 (95% CI 1.46 to 2.04) |
| hr_cause_circulatory | 1.90 |
| hr_cause_circulatory_ci | 1.90 (95% CI 1.58 to 2.29) |
| hr_cause_neoplasms | 1.85 |
| hr_cause_neoplasms_ci | 1.85 (95% CI 1.46 to 2.36) |
| hr_cause_respiratory | 1.89 |
| hr_cause_respiratory_ci | 1.89 (95% CI 1.34 to 2.67) |
| hr_cause_other | 2.14 |
| hr_cause_other_ci | 2.14 (95% CI 1.74 to 2.63) |
| hr_top_recruit_adj | 1.94 |
| hr_top_recruit_adj_ci | 1.94 (95% CI 1.73 to 2.17) |
| c_base | 0.787 |
| c_base_ci | 0.787 (95% CI 0.776 to 0.796) |
| brier_base | 0.1262 |
| brier_base_ci | 0.1262 (95% CI 0.1217 to 0.1313) |
| c_flc | 0.798 |
| c_flc_ci | 0.798 (95% CI 0.788 to 0.806) |
| brier_flc | 0.1225 |
| brier_flc_ci | 0.1225 (95% CI 0.1179 to 0.1276) |
| delta_c | 0.0113 |
| delta_c_ci | 0.0113 (95% CI 0.0085 to 0.0144) |
| delta_brier | -0.0037 |
| delta_brier_ci | -0.0037 (95% CI -0.0050 to -0.0024) |
| oe_flc | 1.018 |
| oe_base | 1.018 |
| obs_10y | 23.5 |
| runtime_min | 4.2 |
