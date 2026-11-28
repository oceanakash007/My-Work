### Missing data by variable

| Variable | Missing (%) |
|---|---|
| Days active (outcome) | 2.0 |
| Sex | 0.1 |
| Grade | 0.8 |
| Race/ethnicity | 6.2 |
| BMI | 7.4 |
| TV hours | 2.5 |
| Sleep hours | 9.2 |
| Strength training days | 8.7 |
| Drives | 6.8 |

_Race/ethnicity combines the Hispanic item with race; race alone was missing for 20.7% of students, mostly Hispanic students._

### Models for days physically active (0-7), complete cases (n = 10,703)

| Model | Parameters | Log-likelihood | AIC |
|---|---|---|---|
| Binomial | 12 | -31,354 | 62,733 |
| Beta-binomial | 13 | -20,954 | 41,933 |
| Proportional-odds logit | 18 | -20,598 | 41,231 |

### Adjusted associations with physical activity: beta-binomial mean model and logistic model for activity on all seven days

| Characteristic | Mean-days OR (MI) | 95% CI | Complete cases | Active all 7 days OR (MI) | 95% CI  | FMI |
|---|---|---|---|---|---|---|
| Female | 0.48 | 0.45 to 0.50 | 0.48 | 0.36 | 0.33 to 0.39 | 0.03 |
| Grade 10 | 0.97 | 0.90 to 1.04 | 0.97 | 0.96 | 0.86 to 1.07 | 0.02 |
| Grade 11 | 0.87 | 0.81 to 0.94 | 0.85 | 0.90 | 0.80 to 1.00 | 0.02 |
| Grade 12 | 0.80 | 0.74 to 0.86 | 0.75 | 0.82 | 0.73 to 0.91 | 0.02 |
| Black | 0.74 | 0.69 to 0.79 | 0.76 | 0.88 | 0.79 to 0.98 | 0.06 |
| Hispanic | 0.83 | 0.78 to 0.88 | 0.83 | 0.86 | 0.78 to 0.95 | 0.10 |
| Asian | 0.73 | 0.63 to 0.84 | 0.74 | 0.67 | 0.54 to 0.85 | 0.10 |
| Other | 0.92 | 0.76 to 1.12 | 0.97 | 1.09 | 0.81 to 1.45 | 0.12 |
| BMI (per 5 kg/m2) | 0.92 | 0.90 to 0.94 | 0.92 | 0.86 | 0.82 to 0.90 | 0.10 |
| TV (per hour) | 0.96 | 0.95 to 0.98 | 0.96 | 0.96 | 0.93 to 0.98 | 0.05 |
| Sleep (per hour) | 1.11 | 1.09 to 1.14 | 1.11 | 1.13 | 1.09 to 1.16 | 0.09 |

_Odds ratios; references: male, grade 9, White. BMI centred at 22, sleep at 7 hours. MI: 20 imputations by chained equations, Rubin's rules. FMI: fraction of missing information._

### Key quantities

| Quantity | Value |
|---|---|
| n | 13,583 |
| pct_race_missing_raw | 20.7 |
| pct_race_missing_hisp | 57 |
| pct_raceeth_missing | 6.2 |
| n_bmi_implausible | 0 |
| n_cc | 10,703 |
| pct_cc | 79 |
| pct_zero | 16 |
| pct_seven | 27 |
| mean_days | 3.90 |
| pct_seven_f | 17 |
| pct_seven_m | 36 |
| r_strength | 0.62 |
| aic_bin | 62,733 |
| aic_bb | 41,933 |
| aic_po | 41,231 |
| rho_bb | 0.45 |
| binom_disp | 3.6 |
| obs_zero | 1,698 |
| exp_zero_bin | 93 |
| exp_zero_bb | 1,631 |
| obs_seven | 2,888 |
| exp_seven_bin | 346 |
| exp_seven_bb | 2,719 |
| n_imp | 20 |
| fmi_max | 0.12 |
| bb_female | 0.48 |
| bb_female_ci | 0.48 (95% CI 0.45 to 0.50) |
| lg_female | 0.36 |
| lg_female_ci | 0.36 (95% CI 0.33 to 0.39) |
| cc_female | 0.48 |
| bb_grade10 | 0.97 |
| bb_grade10_ci | 0.97 (95% CI 0.90 to 1.04) |
| lg_grade10 | 0.96 |
| lg_grade10_ci | 0.96 (95% CI 0.86 to 1.07) |
| cc_grade10 | 0.97 |
| bb_grade11 | 0.87 |
| bb_grade11_ci | 0.87 (95% CI 0.81 to 0.94) |
| lg_grade11 | 0.90 |
| lg_grade11_ci | 0.90 (95% CI 0.80 to 1.00) |
| cc_grade11 | 0.85 |
| bb_grade12 | 0.80 |
| bb_grade12_ci | 0.80 (95% CI 0.74 to 0.86) |
| lg_grade12 | 0.82 |
| lg_grade12_ci | 0.82 (95% CI 0.73 to 0.91) |
| cc_grade12 | 0.75 |
| bb_black | 0.74 |
| bb_black_ci | 0.74 (95% CI 0.69 to 0.79) |
| lg_black | 0.88 |
| lg_black_ci | 0.88 (95% CI 0.79 to 0.98) |
| cc_black | 0.76 |
| bb_hispanic | 0.83 |
| bb_hispanic_ci | 0.83 (95% CI 0.78 to 0.88) |
| lg_hispanic | 0.86 |
| lg_hispanic_ci | 0.86 (95% CI 0.78 to 0.95) |
| cc_hispanic | 0.83 |
| bb_asian | 0.73 |
| bb_asian_ci | 0.73 (95% CI 0.63 to 0.84) |
| lg_asian | 0.67 |
| lg_asian_ci | 0.67 (95% CI 0.54 to 0.85) |
| cc_asian | 0.74 |
| bb_other | 0.92 |
| bb_other_ci | 0.92 (95% CI 0.76 to 1.12) |
| lg_other | 1.09 |
| lg_other_ci | 1.09 (95% CI 0.81 to 1.45) |
| cc_other | 0.97 |
| bb_bmi | 0.92 |
| bb_bmi_ci | 0.92 (95% CI 0.90 to 0.94) |
| lg_bmi | 0.86 |
| lg_bmi_ci | 0.86 (95% CI 0.82 to 0.90) |
| cc_bmi | 0.92 |
| bb_tv | 0.96 |
| bb_tv_ci | 0.96 (95% CI 0.95 to 0.98) |
| lg_tv | 0.96 |
| lg_tv_ci | 0.96 (95% CI 0.93 to 0.98) |
| cc_tv | 0.96 |
| bb_sleep | 1.11 |
| bb_sleep_ci | 1.11 (95% CI 1.09 to 1.14) |
| lg_sleep | 1.13 |
| lg_sleep_ci | 1.13 (95% CI 1.09 to 1.16) |
| cc_sleep | 1.11 |
| max_cc_mi_diff | 0.06 |
| pred_m9 | 5.1 |
| pred_f12 | 3.5 |
| runtime_min | 3.6 |
