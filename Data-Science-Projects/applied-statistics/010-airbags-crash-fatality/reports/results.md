### Front-seat occupants of towed vehicles by airbag availability

| Characteristic | Airbag | No airbag |
|---|---|---|
| Occupants | 14,228 | 11,776 |
| Deaths | 511 | 669 |
| Death rate, unweighted | 3.59% | 5.68% |
| Death rate, weighted | 0.39% | 0.72% |
| Belted (weighted) | 86.7% | 75.1% |
| Frontal impact (weighted) | 60.8% | 65.3% |
| Impact speed 40+ km/h (weighted) | 3.6% | 7.0% |
| Vehicle model year, mean (weighted) | 1996.1 | 1988.4 |

### Odds ratio for death, airbag versus no airbag, under progressive adjustment

| Adjustment | OR (survey-weighted) | Lower 95% | Upper 95% | OR (unweighted) | Lower 95%  | Upper 95%  |
|---|---|---|---|---|---|---|
| Crude | 0.54 | 0.43 | 0.68 | 0.62 | 0.54 | 0.71 |
| + seatbelt | 0.72 | 0.61 | 0.83 | 0.75 | 0.65 | 0.87 |
| + impact speed | 1.07 | 0.90 | 1.27 | 0.97 | 0.83 | 1.13 |
| + frontal impact | 0.97 | 0.79 | 1.18 | 0.88 | 0.75 | 1.02 |
| + occupant age, sex, role | 0.99 | 0.80 | 1.23 | 0.88 | 0.77 | 1.01 |
| + vehicle model year | 0.72 | 0.50 | 1.04 | 0.78 | 0.61 | 1.00 |

_Logistic regression; survey weights are the NASS national inflation factors; standard errors clustered by primary sampling unit._

### Fully adjusted odds ratio for airbags by crash direction (survey-weighted)

| Crash direction | Occupants | Deaths | OR | Lower 95% | Upper 95% |
|---|---|---|---|---|---|
| Frontal | 16690 | 582 | 0.71 | 0.47 | 1.09 |
| Non-frontal | 9314 | 598 | 0.72 | 0.37 | 1.43 |

### Estimates in all vehicles and in the overlap population of model years where both groups are common

| Population | Estimator | Estimate | Lower 95% | Upper 95% |
|---|---|---|---|---|
| All vehicles | Logistic regression, full adjustment (OR) | 0.72 | 0.50 | 1.04 |
| All vehicles | Doubly robust (risk ratio) | 1.83 | 0.56 | 3.88 |
| Model years 1990-1994 | Logistic regression, full adjustment (OR) | 0.69 | 0.43 | 1.09 |
| Model years 1990-1994 | Doubly robust (risk ratio) | 0.75 | 0.50 | 1.13 |

_Propensity scores outside [0.01, 0.99]: 30.8% of occupants overall, 0.0% in the overlap population. Doubly robust intervals from PSU-cluster bootstrap (300 and 300 resamples)._

### Key quantities

| Quantity | Value |
|---|---|
| n_raw | 26,217 |
| n | 26,004 |
| n_deaths | 1,180 |
| n_psu | 27 |
| deff | 11.8 |
| weight_max_share | 0.48 |
| wrate_airbag | 0.39 |
| urate_airbag | 3.59 |
| wrate_none | 0.72 |
| urate_none | 5.68 |
| or_w_crude | 0.54 |
| or_w_crude_ci | 0.54 (95% CI 0.43 to 0.68) |
| or_u_crude | 0.62 |
| or_u_crude_ci | 0.62 (95% CI 0.54 to 0.71) |
| or_w_belt | 0.72 |
| or_w_belt_ci | 0.72 (95% CI 0.61 to 0.83) |
| or_u_belt | 0.75 |
| or_u_belt_ci | 0.75 (95% CI 0.65 to 0.87) |
| or_w_speed | 1.07 |
| or_w_speed_ci | 1.07 (95% CI 0.90 to 1.27) |
| or_u_speed | 0.97 |
| or_u_speed_ci | 0.97 (95% CI 0.83 to 1.13) |
| or_w_frontal | 0.97 |
| or_w_frontal_ci | 0.97 (95% CI 0.79 to 1.18) |
| or_u_frontal | 0.88 |
| or_u_frontal_ci | 0.88 (95% CI 0.75 to 1.02) |
| or_w_occ | 0.99 |
| or_w_occ_ci | 0.99 (95% CI 0.80 to 1.23) |
| or_u_occ | 0.88 |
| or_u_occ_ci | 0.88 (95% CI 0.77 to 1.01) |
| or_w_full | 0.72 |
| or_w_full_ci | 0.72 (95% CI 0.50 to 1.04) |
| or_u_full | 0.78 |
| or_u_full_ci | 0.78 (95% CI 0.61 to 1.00) |
| or_trim | 0.71 |
| or_trim_ci | 0.71 (95% CI 0.50 to 1.01) |
| or_frontal | 0.71 |
| or_frontal_ci | 0.71 (95% CI 0.47 to 1.09) |
| or_nonfrontal | 0.72 |
| or_nonfrontal_ci | 0.72 (95% CI 0.37 to 1.43) |
| or_given_deploy | 0.46 |
| or_given_deploy_ci | 0.46 (95% CI 0.29 to 0.71) |
| or_deploy_itself | 2.13 |
| or_deploy_itself_ci | 2.13 (95% CI 1.57 to 2.88) |
| dr_rd | 5.4 |
| dr_rd_ci | 5.4 (95% CI -2.7 to 24.1) |
| dr_rr | 1.83 |
| dr_rr_ci | 1.83 (95% CI 0.56 to 3.88) |
| dr_risk_airbag | 1.19 |
| dr_risk_none | 0.65 |
| e_value_point | 3.07 |
| e_value_ci | 1.00 |
| n_boot | 300 |
| ps_min | 0.010 |
| ps_max | 0.990 |
| ps_clipped_pct | 30.8 |
| overlap_first | 1990 |
| overlap_last | 1994 |
| n_overlap | 7,618 |
| deaths_overlap | 371 |
| or_overlap | 0.69 |
| or_overlap_ci | 0.69 (95% CI 0.43 to 1.09) |
| dr_rr_overlap | 0.75 |
| dr_rr_overlap_ci | 0.75 (95% CI 0.50 to 1.13) |
| dr_rd_overlap | -1.4 |
| dr_rd_overlap_ci | -1.4 (95% CI -4.0 to 0.6) |
| ps_clipped_overlap_pct | 0.0 |
| e_value_overlap | 1.99 |
| runtime_min | 1.7 |
