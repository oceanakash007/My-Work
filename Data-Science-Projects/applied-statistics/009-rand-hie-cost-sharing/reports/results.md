### Participants and unadjusted annual outcomes by plan

| Plan | People | Person-years | Mean years observed | Any use | Spending ($) | Physician visits | Any inpatient |
|---|---|---|---|---|---|---|---|
| Free | 1980 | 6822 | 3.45 | 86.7% | 198 | 3.55 | 10.2% |
| 25% | 1162 | 4065 | 3.50 | 78.7% | 168 | 2.79 | 8.3% |
| 50% | 385 | 1401 | 3.64 | 77.2% | 178 | 2.56 | 7.2% |
| 95% | 824 | 2653 | 3.22 | 65.2% | 130 | 2.11 | 7.6% |
| Individual deductible | 1561 | 5249 | 3.36 | 72.6% | 160 | 2.47 | 9.3% |

_Spending in nominal dollars of the study years, as distributed._

### Effects of each plan relative to free care (site and year fixed effects, baseline covariates)

| Outcome | Plan vs Free | Estimate | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Any use (percentage points) | 25% | -7.98 | -9.79 | -6.17 |
| Any use (percentage points) | 50% | -11.67 | -14.71 | -8.64 |
| Any use (percentage points) | 95% | -19.72 | -22.24 | -17.21 |
| Any use (percentage points) | Individual deductible | -14.37 | -16.22 | -12.52 |
| Spending ($) | 25% | -27.70 | -56.35 | 0.96 |
| Spending ($) | 50% | -24.59 | -96.74 | 47.55 |
| Spending ($) | 95% | -56.88 | -88.96 | -24.80 |
| Spending ($) | Individual deductible | -42.39 | -68.21 | -16.56 |
| Physician visits (rate ratio) | 25% | 0.77 | 0.70 | 0.84 |
| Physician visits (rate ratio) | 50% | 0.67 | 0.59 | 0.76 |
| Physician visits (rate ratio) | 95% | 0.65 | 0.58 | 0.73 |
| Physician visits (rate ratio) | Individual deductible | 0.68 | 0.62 | 0.74 |
| Any inpatient (pp) | 25% | -1.67 | -2.94 | -0.39 |
| Any inpatient (pp) | 50% | -2.64 | -4.32 | -0.96 |
| Any inpatient (pp) | 95% | -2.48 | -3.87 | -1.09 |
| Any inpatient (pp) | Individual deductible | -0.95 | -2.14 | 0.23 |

_Linear models for any use, spending and any inpatient use; Poisson model for visits. Standard errors clustered by person._

### Predicted mean annual spending per person under each plan (two-part models, sample-averaged)

| Plan | Two-part, gamma GLM | Lower 95% | Upper 95% | Two-part, log-OLS + smearing | Relative to Free (gamma) |
|---|---|---|---|---|---|
| Free | 198 | 184 | 217 | 197 | +0% |
| 25% | 163 | 140 | 187 | 162 | -18% |
| 50% | 204 | 141 | 284 | 192 | +3% |
| 95% | 129 | 109 | 143 | 133 | -35% |
| Individual deductible | 159 | 145 | 178 | 159 | -20% |

_Intervals from 200 bootstrap resamples of persons._

### Key quantities

| Quantity | Value |
|---|---|
| n_obs | 20,190 |
| n_persons | 5,912 |
| n_sites | 6 |
| any_use_25 | -8.0 |
| any_use_25_ci | -8.0 (95% CI -9.8 to -6.2) |
| any_use_50 | -11.7 |
| any_use_50_ci | -11.7 (95% CI -14.7 to -8.6) |
| any_use_95 | -19.7 |
| any_use_95_ci | -19.7 (95% CI -22.2 to -17.2) |
| any_use_idp | -14.4 |
| any_use_idp_ci | -14.4 (95% CI -16.2 to -12.5) |
| meddol_25 | -27.7 |
| meddol_25_ci | -27.7 (95% CI -56.4 to 1.0) |
| meddol_50 | -24.6 |
| meddol_50_ci | -24.6 (95% CI -96.7 to 47.6) |
| meddol_95 | -56.9 |
| meddol_95_ci | -56.9 (95% CI -89.0 to -24.8) |
| meddol_idp | -42.4 |
| meddol_idp_ci | -42.4 (95% CI -68.2 to -16.6) |
| mdvis_25 | 0.77 |
| mdvis_25_ci | 0.77 (95% CI 0.70 to 0.84) |
| mdvis_50 | 0.67 |
| mdvis_50_ci | 0.67 (95% CI 0.59 to 0.76) |
| mdvis_95 | 0.65 |
| mdvis_95_ci | 0.65 (95% CI 0.58 to 0.73) |
| mdvis_idp | 0.68 |
| mdvis_idp_ci | 0.68 (95% CI 0.62 to 0.74) |
| any_inpatient_25 | -1.7 |
| any_inpatient_25_ci | -1.7 (95% CI -2.9 to -0.4) |
| any_inpatient_50 | -2.6 |
| any_inpatient_50_ci | -2.6 (95% CI -4.3 to -1.0) |
| any_inpatient_95 | -2.5 |
| any_inpatient_95_ci | -2.5 (95% CI -3.9 to -1.1) |
| any_inpatient_idp | -1.0 |
| any_inpatient_idp_ci | -1.0 (95% CI -2.1 to 0.2) |
| meddol_95_noadj | -61.8 |
| meddol_95_noadj_ci | -61.8 (95% CI -95.9 to -27.7) |
| rel_95_free | -35 |
| rel_95_free_ci | -35 (95% CI -46 to -25) |
| pred_free | 198 |
| pred_95 | 129 |
| pred_free_logols | 197 |
| pred_95_logols | 133 |
| arc_25_95 | -0.20 |
| arc_25_95_ci | -0.20 (95% CI -0.38 to -0.04) |
| n_boot | 200 |
| runtime_min | 2.5 |
