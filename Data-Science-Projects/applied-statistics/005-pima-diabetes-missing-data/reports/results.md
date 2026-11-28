### Recorded zeros treated as missing, overall and by diabetes status

| Variable | Missing (zero) n | Missing % | Missing % if diabetes | Missing % if no diabetes |
|---|---|---|---|---|
| Glucose | 5 | 0.7 | 0.7 | 0.6 |
| Diastolic BP | 35 | 4.6 | 6.0 | 3.8 |
| Skinfold | 227 | 29.6 | 32.8 | 27.8 |
| Insulin | 374 | 48.7 | 51.5 | 47.2 |
| BMI | 11 | 1.4 | 0.7 | 1.8 |

### Predictors of missing insulin (logistic regression on observed variables)

| Predictor | OR | Lower 95% | Upper 95% | p |
|---|---|---|---|---|
| Pregnancies (per 1) | 1.03 | 0.98 | 1.09 | 0.244 |
| Glucose (per 10 mg/dl) | 0.94 | 0.89 | 1.00 | 0.043 |
| BMI (per 5 kg/m2) | 0.87 | 0.78 | 0.98 | 0.023 |
| Pedigree function (per 0.5) | 0.57 | 0.44 | 0.74 | <0.001 |
| Age (per 10 years) | 1.46 | 1.24 | 1.72 | <0.001 |
| Diabetes | 1.44 | 0.98 | 2.12 | 0.064 |

### Odds ratios (95% CI) for diabetes under five missing-data strategies

| Predictor | Zeros as values | Complete cases | Mean imputation | Mean + missing indicator | Multiple imputation |
|---|---|---|---|---|---|
| Pregnancies (per 1) | 1.13 (1.06-1.20) | 1.09 (0.97-1.21) | 1.13 (1.06-1.21) | 1.13 (1.06-1.21) | 1.13 (1.06-1.21) |
| Glucose (per 10 mg/dl) | 1.42 (1.32-1.53) | 1.47 (1.31-1.64) | 1.45 (1.35-1.57) | 1.46 (1.35-1.58) | 1.45 (1.33-1.58) |
| Diastolic BP (per 10 mmHg) | 0.88 (0.79-0.97) | 0.99 (0.78-1.24) | 0.92 (0.77-1.08) | 0.90 (0.76-1.07) | 0.92 (0.78-1.09) |
| Skinfold (per 10 mm) | 1.01 (0.88-1.15) | 1.12 (0.80-1.56) | 1.04 (0.80-1.34) | 1.04 (0.80-1.35) | 1.04 (0.80-1.35) |
| Insulin (per 50 uU/ml) | 0.94 (0.86-1.03) | 0.96 (0.84-1.09) | 0.96 (0.86-1.08) | 0.97 (0.86-1.09) | 0.99 (0.86-1.13) |
| BMI (per 5 kg/m2) | 1.57 (1.35-1.82) | 1.42 (1.09-1.86) | 1.59 (1.34-1.90) | 1.62 (1.35-1.93) | 1.57 (1.28-1.93) |
| Pedigree function (per 0.5) | 1.60 (1.20-2.15) | 1.77 (1.16-2.69) | 1.54 (1.15-2.06) | 1.63 (1.21-2.20) | 1.55 (1.16-2.07) |
| Age (per 10 years) | 1.16 (0.97-1.39) | 1.40 (0.98-2.01) | 1.14 (0.95-1.37) | 1.13 (0.94-1.36) | 1.14 (0.94-1.38) |

_Multiple imputation: 20 imputations by chained equations including the outcome, pooled with Rubin's rules. Complete cases: n = 392._

### Cross-validated predictive performance (10 repeats of 5-fold CV; means over repeats)

| Strategy | AUC | AUC range | Brier | Calibration slope | ECE |
|---|---|---|---|---|---|
| Zeros as values | 0.829 | 0.824-0.833 | 0.1578 | 0.92 | 0.029 |
| Mean imputation | 0.835 | 0.831-0.837 | 0.1572 | 0.93 | 0.036 |
| Mean + missing indicator | 0.832 | 0.826-0.839 | 0.1578 | 0.85 | 0.038 |
| Multiple imputation | 0.836 | 0.832-0.839 | 0.1564 | 0.94 | 0.039 |

_Imputation models inside each fold were fitted on training folds only and never used the outcome._

### Simulation study (200 replications): bias, RMSE and 95% CI coverage of log-odds coefficients

| Strategy | Coefficient | Bias | RMSE | Coverage | CI width |
|---|---|---|---|---|---|
| Zeros as values | Insulin (per 50 uU/ml) | -0.094 | 0.123 | 70% | 0.266 |
| Zeros as values | Skinfold (per 10 mm) | -0.072 | 0.126 | 88% | 0.404 |
| Zeros as values | Glucose (per 10 mg/dl) | +0.043 | 0.075 | 88% | 0.228 |
| Zeros as values | BMI (per 5 kg/m2) | +0.080 | 0.162 | 86% | 0.466 |
| Complete cases | Insulin (per 50 uU/ml) | -0.087 | 0.153 | 83% | 0.393 |
| Complete cases | Skinfold (per 10 mm) | +0.085 | 0.274 | 94% | 0.990 |
| Complete cases | Glucose (per 10 mg/dl) | +0.054 | 0.118 | 90% | 0.352 |
| Complete cases | BMI (per 5 kg/m2) | -0.016 | 0.217 | 94% | 0.786 |
| Mean imputation | Insulin (per 50 uU/ml) | -0.096 | 0.143 | 76% | 0.334 |
| Mean imputation | Skinfold (per 10 mm) | -0.010 | 0.181 | 98% | 0.756 |
| Mean imputation | Glucose (per 10 mg/dl) | +0.040 | 0.075 | 92% | 0.233 |
| Mean imputation | BMI (per 5 kg/m2) | +0.045 | 0.160 | 92% | 0.531 |
| Mean + missing indicator | Insulin (per 50 uU/ml) | -0.091 | 0.143 | 78% | 0.341 |
| Mean + missing indicator | Skinfold (per 10 mm) | +0.011 | 0.186 | 98% | 0.774 |
| Mean + missing indicator | Glucose (per 10 mg/dl) | +0.048 | 0.082 | 88% | 0.237 |
| Mean + missing indicator | BMI (per 5 kg/m2) | +0.055 | 0.166 | 90% | 0.537 |
| Multiple imputation | Insulin (per 50 uU/ml) | -0.038 | 0.086 | 97% | 0.367 |
| Multiple imputation | Skinfold (per 10 mm) | +0.009 | 0.165 | 98% | 0.826 |
| Multiple imputation | Glucose (per 10 mg/dl) | +0.035 | 0.073 | 96% | 0.266 |
| Multiple imputation | BMI (per 5 kg/m2) | +0.013 | 0.159 | 96% | 0.601 |

_Plasmode design: each replication resamples the 392 complete cases with replacement and then imposes missingness; the estimand is the coefficient in the full 392-woman population. Missingness of insulin follows the logistic model estimated on the real data (depends on observed variables and on diabetes); skinfold is missing with insulin as observed; blood pressure is missing completely at random._

### Key quantities

| Quantity | Value |
|---|---|
| n | 768 |
| n_cases | 268 |
| n_complete | 392 |
| pct_incomplete | 49.0 |
| prev_all | 34.9 |
| prev_complete | 33.2 |
| insulin_missing_pct | 48.7 |
| skin_missing_pct | 29.6 |
| mech_or_diabetes | 1.44 |
| mech_or_diabetes_ci | 1.44 (95% CI 0.98 to 2.12) |
| mech_p_age | 0.000 |
| or_insulin_zeros | 0.94 |
| or_insulin_zeros_ci | 0.94 (95% CI 0.86 to 1.03) |
| or_skin_zeros | 1.01 |
| or_skin_zeros_ci | 1.01 (95% CI 0.88 to 1.15) |
| or_bp_zeros | 0.88 |
| or_bp_zeros_ci | 0.88 (95% CI 0.79 to 0.97) |
| or_glucose_zeros | 1.42 |
| or_glucose_zeros_ci | 1.42 (95% CI 1.32 to 1.53) |
| or_bmi_zeros | 1.57 |
| or_bmi_zeros_ci | 1.57 (95% CI 1.35 to 1.82) |
| or_insulin_complete | 0.96 |
| or_insulin_complete_ci | 0.96 (95% CI 0.84 to 1.09) |
| or_skin_complete | 1.12 |
| or_skin_complete_ci | 1.12 (95% CI 0.80 to 1.56) |
| or_bp_complete | 0.99 |
| or_bp_complete_ci | 0.99 (95% CI 0.78 to 1.24) |
| or_glucose_complete | 1.47 |
| or_glucose_complete_ci | 1.47 (95% CI 1.31 to 1.64) |
| or_bmi_complete | 1.42 |
| or_bmi_complete_ci | 1.42 (95% CI 1.09 to 1.86) |
| or_insulin_mean | 0.96 |
| or_insulin_mean_ci | 0.96 (95% CI 0.86 to 1.08) |
| or_skin_mean | 1.04 |
| or_skin_mean_ci | 1.04 (95% CI 0.80 to 1.34) |
| or_bp_mean | 0.92 |
| or_bp_mean_ci | 0.92 (95% CI 0.77 to 1.08) |
| or_glucose_mean | 1.45 |
| or_glucose_mean_ci | 1.45 (95% CI 1.35 to 1.57) |
| or_bmi_mean | 1.59 |
| or_bmi_mean_ci | 1.59 (95% CI 1.34 to 1.90) |
| or_insulin_indicator | 0.97 |
| or_insulin_indicator_ci | 0.97 (95% CI 0.86 to 1.09) |
| or_skin_indicator | 1.04 |
| or_skin_indicator_ci | 1.04 (95% CI 0.80 to 1.35) |
| or_bp_indicator | 0.90 |
| or_bp_indicator_ci | 0.90 (95% CI 0.76 to 1.07) |
| or_glucose_indicator | 1.46 |
| or_glucose_indicator_ci | 1.46 (95% CI 1.35 to 1.58) |
| or_bmi_indicator | 1.62 |
| or_bmi_indicator_ci | 1.62 (95% CI 1.35 to 1.93) |
| or_insulin_mi | 0.99 |
| or_insulin_mi_ci | 0.99 (95% CI 0.86 to 1.13) |
| or_skin_mi | 1.04 |
| or_skin_mi_ci | 1.04 (95% CI 0.80 to 1.35) |
| or_bp_mi | 0.92 |
| or_bp_mi_ci | 0.92 (95% CI 0.78 to 1.09) |
| or_glucose_mi | 1.45 |
| or_glucose_mi_ci | 1.45 (95% CI 1.33 to 1.58) |
| or_bmi_mi | 1.57 |
| or_bmi_mi_ci | 1.57 (95% CI 1.28 to 1.93) |
| width_ratio_cc_mi | 1.40 |
| auc_zeros | 0.829 |
| slope_zeros | 0.92 |
| auc_mean | 0.835 |
| slope_mean | 0.93 |
| auc_indicator | 0.832 |
| slope_indicator | 0.85 |
| auc_mi | 0.836 |
| slope_mi | 0.94 |
| auc_diff_mi_zeros_mean | 0.0076 |
| auc_diff_mi_zeros_min | 0.0057 |
| auc_diff_mi_zeros_max | 0.0113 |
| sim_missing_insulin_pct | 43.4 |
| sim_cover_insulin_zeros | 70 |
| sim_bias_insulin_zeros | -0.094 |
| sim_cover_skin_zeros | 88 |
| sim_bias_skin_zeros | -0.072 |
| sim_cover_glucose_zeros | 88 |
| sim_bias_glucose_zeros | +0.043 |
| sim_cover_bmi_zeros | 86 |
| sim_bias_bmi_zeros | +0.080 |
| sim_cover_insulin_complete | 83 |
| sim_bias_insulin_complete | -0.087 |
| sim_cover_skin_complete | 94 |
| sim_bias_skin_complete | +0.085 |
| sim_cover_glucose_complete | 90 |
| sim_bias_glucose_complete | +0.054 |
| sim_cover_bmi_complete | 94 |
| sim_bias_bmi_complete | -0.016 |
| sim_cover_insulin_mean | 76 |
| sim_bias_insulin_mean | -0.096 |
| sim_cover_skin_mean | 98 |
| sim_bias_skin_mean | -0.010 |
| sim_cover_glucose_mean | 92 |
| sim_bias_glucose_mean | +0.040 |
| sim_cover_bmi_mean | 92 |
| sim_bias_bmi_mean | +0.045 |
| sim_cover_insulin_indicator | 78 |
| sim_bias_insulin_indicator | -0.091 |
| sim_cover_skin_indicator | 98 |
| sim_bias_skin_indicator | +0.011 |
| sim_cover_glucose_indicator | 88 |
| sim_bias_glucose_indicator | +0.048 |
| sim_cover_bmi_indicator | 90 |
| sim_bias_bmi_indicator | +0.055 |
| sim_cover_insulin_mi | 97 |
| sim_bias_insulin_mi | -0.038 |
| sim_cover_skin_mi | 98 |
| sim_bias_skin_mi | +0.009 |
| sim_cover_glucose_mi | 96 |
| sim_bias_glucose_mi | +0.035 |
| sim_cover_bmi_mi | 96 |
| sim_bias_bmi_mi | +0.013 |
| sim_reps | 200 |
| runtime_min | 8.4 |
