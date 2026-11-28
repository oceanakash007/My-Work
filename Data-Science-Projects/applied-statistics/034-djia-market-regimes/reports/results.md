### Model comparison: Gaussian HMMs with 1-4 states (full sample) and out-of-sample predictive log score (1980-2023, trained to 1979)

| States | Parameters | Log-likelihood (full) | BIC (full) | Out-of-sample log score per week |
|---|---|---|---|---|
| 1 | 2 | -16,610 | 33,239 | -2.2641 |
| 2 | 7 | -15,615 | 31,292 | -2.1514 |
| 3 | 14 | -15,473 | 31,070 | -2.1346 |
| 4 | 23 | -15,436 | 31,076 | -2.1352 |
| i.i.d. Student t | 3 | -16,006 | 32,039 | -2.1834 |

### Parameters of the 3-state model (full sample)

| Regime | Mean weekly return (%) | SD (%) | Annualised volatility (%) | P(stay) | Expected duration (weeks) | Share of weeks (Viterbi) |
|---|---|---|---|---|---|---|
| Calm | 0.253 | 1.40 | 10 | 0.975 | 40 | 51% |
| Normal | 0.071 | 2.43 | 18 | 0.958 | 24 | 44% |
| Turbulent | -0.828 | 5.58 | 40 | 0.928 | 14 | 6% |

### Key quantities

| Quantity | Value |
|---|---|
| n_weeks | 7,220 |
| first | 1885-02-27 |
| last | 2023-11-24 |
| mean_w | 0.097 |
| sd_w | 2.41 |
| kurt | 5.6 |
| n_train | 4,929 |
| n_test | 2,291 |
| k_bic | 3 |
| k_oos | 3 |
| oos_1 | -2.2641 |
| oos_2 | -2.1514 |
| oos_3 | -2.1346 |
| oos_4 | -2.1352 |
| oos_t | -2.1834 |
| gain_vs_t | 0.0488 |
| gain_vs_t_z | 7.1 |
| gain_vs_1 | 0.1295 |
| mu_0 | 0.25 |
| vol_0 | 10 |
| dur_0 | 40 |
| share_0 | 51 |
| mu_1 | 0.07 |
| vol_1 | 18 |
| dur_1 | 24 |
| share_1 | 44 |
| mu_2 | -0.83 |
| vol_2 | 40 |
| dur_2 | 14 |
| share_2 | 6 |
| turb_1930s | 42 |
| turb_1950s | 0 |
| turb_2000s | 9 |
| turb_peak_decade | 1930s |
| runtime_min | 4.8 |
