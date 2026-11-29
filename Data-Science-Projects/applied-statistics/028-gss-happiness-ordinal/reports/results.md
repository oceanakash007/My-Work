### Ordered logit and cutpoint-specific odds ratios for happiness

| Characteristic | Ordered logit OR | 95% CI | OR: at least pretty happy | OR: very happy | Brant z |
|---|---|---|---|---|---|
| Family income < $10,000 | 0.52 | 0.46 to 0.59 | 0.40 | 0.67 | 5.9 |
| Family income $10,000-19,999 | 0.66 | 0.60 to 0.73 | 0.58 | 0.69 | 2.2 |
| Family income $20,000-24,999 | 0.71 | 0.63 to 0.80 | 0.58 | 0.77 | 3.2 |
| Married or widowed (asked divorce item) | 2.08 | 1.92 to 2.24 | 1.87 | 2.22 | 2.5 |
| Previously divorced or separated | 0.99 | 0.89 to 1.09 | 0.92 | 1.00 | 0.8 |
| Ever widowed | 1.14 | 0.92 to 1.43 | 0.96 | 1.24 | 1.6 |
| Unemployed, laid off | 0.53 | 0.43 to 0.64 | 0.48 | 0.59 | 1.3 |
| Retired | 1.06 | 0.96 to 1.18 | 0.90 | 1.12 | 2.4 |
| Attends religious services weekly | 1.39 | 1.29 to 1.50 | 1.25 | 1.44 | 2.0 |
| Never attends | 0.84 | 0.77 to 0.92 | 0.78 | 0.88 | 1.6 |
| Female | 0.98 | 0.91 to 1.04 | 0.95 | 0.98 | 0.5 |
| Black | 0.78 | 0.71 to 0.87 | 0.67 | 0.87 | 3.2 |
| Years of education (per year) | 1.05 | 1.04 to 1.06 | 1.06 | 1.05 | -1.1 |
| Children under 18 in household | 0.93 | 0.86 to 0.99 | 0.97 | 0.92 | -0.9 |
| Lived with both parents at 16 | 1.07 | 0.99 to 1.15 | 1.10 | 1.05 | -0.8 |

_All models include survey-year indicators. Reference: income $25,000 or more, not asked the divorce item (never married, or currently divorced or separated). Previously divorced is relative to married or widowed respondents never divorced. Brant z: difference between cutpoint-specific log odds ratios divided by its bootstrap SE._

### Average marginal effects from the ordered logit

| Characteristic | Change in P(very happy), pp | Change in P(not too happy), pp |
|---|---|---|
| Family income < $10,000 | -11.6 | +7.8 |
| Married or widowed (asked divorce item) | +14.3 | -7.5 |
| Previously divorced or separated | -0.3 | +0.1 |
| Ever widowed | +2.7 | -1.3 |
| Unemployed, laid off | -11.1 | +7.9 |
| Attends religious services weekly | +6.7 | -3.2 |
| Female | -0.5 | +0.2 |
| Black | -4.7 | +2.6 |

### Key quantities

| Quantity | Value |
|---|---|
| n_raw | 17,137 |
| pct_income_top | 65 |
| n | 14,735 |
| pct_not | 12 |
| pct_pretty | 58 |
| pct_very | 30 |
| very_low_inc | 19 |
| very_high_inc | 35 |
| not_low_inc | 26 |
| not_high_inc | 8 |
| brant_stat | 118.4 |
| brant_df | 21 |
| brant_p | 1.4e-15 |
| po_inclt10 | 0.52 |
| po_inclt10_ci | 0.52 (95% CI 0.46 to 0.59) |
| lo_inclt10 | 0.40 |
| hi_inclt10 | 0.67 |
| z_inclt10 | 5.9 |
| po_inc1020 | 0.66 |
| po_inc1020_ci | 0.66 (95% CI 0.60 to 0.73) |
| lo_inc1020 | 0.58 |
| hi_inc1020 | 0.69 |
| z_inc1020 | 2.2 |
| po_inc2025 | 0.71 |
| po_inc2025_ci | 0.71 (95% CI 0.63 to 0.80) |
| lo_inc2025 | 0.58 |
| hi_inc2025 | 0.77 |
| z_inc2025 | 3.2 |
| po_evermarried | 2.08 |
| po_evermarried_ci | 2.08 (95% CI 1.92 to 2.24) |
| lo_evermarried | 1.87 |
| hi_evermarried | 2.22 |
| z_evermarried | 2.5 |
| po_everdivorced | 0.99 |
| po_everdivorced_ci | 0.99 (95% CI 0.89 to 1.09) |
| lo_everdivorced | 0.92 |
| hi_everdivorced | 1.00 |
| z_everdivorced | 0.8 |
| po_widowed | 1.14 |
| po_widowed_ci | 1.14 (95% CI 0.92 to 1.43) |
| lo_widowed | 0.96 |
| hi_widowed | 1.24 |
| z_widowed | 1.6 |
| po_unemployednow | 0.53 |
| po_unemployednow_ci | 0.53 (95% CI 0.43 to 0.64) |
| lo_unemployednow | 0.48 |
| hi_unemployednow | 0.59 |
| z_unemployednow | 1.3 |
| po_retired | 1.06 |
| po_retired_ci | 1.06 (95% CI 0.96 to 1.18) |
| lo_retired | 0.90 |
| hi_retired | 1.12 |
| z_retired | 2.4 |
| po_attendweekly | 1.39 |
| po_attendweekly_ci | 1.39 (95% CI 1.29 to 1.50) |
| lo_attendweekly | 1.25 |
| hi_attendweekly | 1.44 |
| z_attendweekly | 2.0 |
| po_attendnever | 0.84 |
| po_attendnever_ci | 0.84 (95% CI 0.77 to 0.92) |
| lo_attendnever | 0.78 |
| hi_attendnever | 0.88 |
| z_attendnever | 1.6 |
| po_female | 0.98 |
| po_female_ci | 0.98 (95% CI 0.91 to 1.04) |
| lo_female | 0.95 |
| hi_female | 0.98 |
| z_female | 0.5 |
| po_black | 0.78 |
| po_black_ci | 0.78 (95% CI 0.71 to 0.87) |
| lo_black | 0.67 |
| hi_black | 0.87 |
| z_black | 3.2 |
| po_educc | 1.05 |
| po_educc_ci | 1.05 (95% CI 1.04 to 1.06) |
| lo_educc | 1.06 |
| hi_educc | 1.05 |
| z_educc | -1.1 |
| po_kids | 0.93 |
| po_kids_ci | 0.93 (95% CI 0.86 to 0.99) |
| lo_kids | 0.97 |
| hi_kids | 0.92 |
| z_kids | -0.9 |
| po_livedbothparents | 1.07 |
| po_livedbothparents_ci | 1.07 (95% CI 0.99 to 1.15) |
| lo_livedbothparents | 1.10 |
| hi_livedbothparents | 1.05 |
| z_livedbothparents | -0.8 |
| n_nonprop | 7 |
| ame_very_inclt10 | -11.6 |
| ame_not_inclt10 | 7.8 |
| ame_very_evermarried | 14.3 |
| ame_not_evermarried | -7.5 |
| ame_very_everdivorced | -0.3 |
| ame_not_everdivorced | 0.1 |
| ame_very_widowed | 2.7 |
| ame_not_widowed | -1.3 |
| ame_very_unemployednow | -11.1 |
| ame_not_unemployednow | 7.9 |
| ame_very_attendweekly | 6.7 |
| ame_not_attendweekly | -3.2 |
| ame_very_female | -0.5 |
| ame_not_female | 0.2 |
| ame_very_black | -4.7 |
| ame_not_black | 2.6 |
| runtime_min | 0.2 |
