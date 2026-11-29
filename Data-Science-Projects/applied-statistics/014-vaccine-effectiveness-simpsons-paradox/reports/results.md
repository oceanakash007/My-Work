### Case fatality by age group and vaccination status, Delta variant cases in England

| Age group | Vaccinated: deaths / cases | Risk (%) | Unvaccinated: deaths / cases | Risk (%)  | Risk ratio | 95% CI |
|---|---|---|---|---|---|---|
| Under 50 | 21 / 89,807 | 0.023 | 48 / 147,612 | 0.033 | 0.72 | 0.43 to 1.20 |
| 50 and over | 460 / 27,307 | 1.685 | 205 / 3,440 | 5.959 | 0.28 | 0.24 to 0.33 |
| All ages (crude) | 481 / 117,114 | 0.411 | 253 / 151,052 | 0.167 | 2.45 | 2.11 to 2.85 |

_Risk ratio: vaccinated vs unvaccinated; Katz log-scale 95% confidence intervals._

### Age-standardised case fatality and risk ratios under three standard populations

| Standard population | Vaccinated risk (%) | Unvaccinated risk (%) | Risk ratio | 95% CI |
|---|---|---|---|---|
| All cases | 0.214 | 0.712 | 0.30 | 0.26 to 0.35 |
| Unvaccinated cases | 0.061 | 0.167 | 0.37 | 0.30 to 0.45 |
| Vaccinated cases | 0.411 | 1.414 | 0.29 | 0.25 to 0.34 |

_Direct standardisation over the two age groups; delta-method 95% confidence intervals on the log scale._

### Risk ratio in the 50-and-over stratum after correcting for residual confounding by age within the stratum

| Vaccinated cases older by (years) | Adjusted risk ratio, 50 and over | Lower 95% | Upper 95% |
|---|---|---|---|
| 0 | 0.28 | 0.24 | 0.33 |
| 2 | 0.22 | 0.19 | 0.26 |
| 4 | 0.17 | 0.15 | 0.20 |
| 6 | 0.14 | 0.12 | 0.16 |
| 8 | 0.11 | 0.09 | 0.13 |
| 10 | 0.08 | 0.07 | 0.10 |

_Assumes log risk of death rises by 0.121 per year of age (Levin et al. 2020)._

### Key quantities

| Quantity | Value |
|---|---|
| n_cases | 268,166 |
| n_deaths | 734 |
| n_vax | 117,114 |
| n_unvax | 151,052 |
| rr_young | 0.72 |
| rr_young_ci | 0.72 (95% CI 0.43 to 1.20) |
| risk_vax_young | 0.023 |
| risk_unvax_young | 0.033 |
| rr_old | 0.28 |
| rr_old_ci | 0.28 (95% CI 0.24 to 0.33) |
| risk_vax_old | 1.685 |
| risk_unvax_old | 5.959 |
| rr_crude | 2.45 |
| rr_crude_ci | 2.45 (95% CI 2.11 to 2.85) |
| risk_vax_crude | 0.411 |
| risk_unvax_crude | 0.167 |
| pct_old_vax | 23.3 |
| pct_old_unvax | 2.3 |
| pct_vax_old | 89 |
| pct_vax_young | 38 |
| old_share_deaths | 91 |
| rr_mh | 0.32 |
| rr_mh_ci | 0.32 (95% CI 0.28 to 0.38) |
| q_homog | 11.6 |
| p_homog | 6.6e-04 |
| rr_std_all | 0.30 |
| rr_std_all_ci | 0.30 (95% CI 0.26 to 0.35) |
| rr_std_unvax | 0.37 |
| rr_std_unvax_ci | 0.37 (95% CI 0.30 to 0.45) |
| rr_std_vax | 0.29 |
| rr_std_vax_ci | 0.29 (95% CI 0.25 to 0.34) |
| diff_crude | +0.243 |
| diff_rate | -0.555 |
| diff_comp | +0.798 |
| or_vax_young | 0.72 |
| or_vax_old | 0.27 |
| p_interaction | 3.8e-04 |
| or_crude | 2.46 |
| rr_old_shift_five | 0.15 |
| doubling_years | 5.7 |
| shift_to_null_years | 9.1 |
| evalue_old | 6.5 |
| evalue_old_ci | 5.5 |
| evalue_mh | 5.7 |
| sim_reps | 2,000 |
| sim_crude_median | 4.23 |
| sim_pct_paradox | 100 |
| threshold_pct_old | 5.1 |
| runtime_min | 0.2 |
