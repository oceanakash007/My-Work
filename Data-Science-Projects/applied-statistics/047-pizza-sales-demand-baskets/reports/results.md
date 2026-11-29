### One-day-ahead forecasts of daily pizzas sold (56 test days)

| Method | MAE (pizzas/day) | RMSE | MASE | MAPE (%) |
|---|---|---|---|---|
| Same weekday last week | 25.7 | 37.1 | 1.345 | 18.7 |
| Mean of last 4 same weekdays | 24.2 | 33.4 | 1.265 | 18.1 |
| Mean of last 28 days | 23.9 | 34.0 | 1.251 | 18.0 |
| Poisson GLM (weekday, holiday, trend) | 19.9 | 28.8 | 1.040 | 15.1 |

_MASE scales by the in-sample mean absolute difference between days one week apart (training period only, ignoring closures)._

### The eight pizza pairs with the highest lift (496 pairs tested; 21,350 orders)

| Pair | Orders | Support (%) | Lift | Fisher p | Permutation p | Significant (FDR 5%) |
|---|---|---|---|---|---|---|
| ital_veggie + pep_msh_pep | 88 | 0.41 | 1.50 | 0.000 | 0.006 | no |
| ital_veggie + soppressata | 60 | 0.28 | 1.43 | 0.003 | 0.030 | no |
| brie_carre + ckn_pesto | 30 | 0.14 | 1.42 | 0.034 | 0.156 | no |
| mediterraneo + the_greek | 82 | 0.38 | 1.41 | 0.001 | 0.026 | no |
| brie_carre + spinach_supr | 29 | 0.14 | 1.41 | 0.042 | 0.181 | no |
| ckn_pesto + veggie_veg | 90 | 0.42 | 1.40 | 0.001 | 0.017 | no |
| four_cheese + ital_veggie | 111 | 0.52 | 1.38 | 0.000 | 0.012 | no |
| ckn_pesto + mediterraneo | 55 | 0.26 | 1.37 | 0.011 | 0.089 | no |

_Permutation null: pizza names shuffled across order lines 1000 times, preserving order sizes and pizza totals. FDR: Benjamini-Hochberg over all pairs._

### Key quantities

| Quantity | Value |
|---|---|
| n_lines | 49,574 |
| n_orders | 21,350 |
| n_pizzas | 32 |
| revenue | 818 |
| n_open_days | 358 |
| mean_order_size | 2.32 |
| pct_single | 38 |
| mean_daily | 138 |
| lr_month | 38.1 |
| p_month | 0.000 |
| disp_daily | 2.74 |
| fri_vs_mon | +24 |
| sun_vs_mon | -13 |
| mae_sn | 25.7 |
| mape_sn | 18.7 |
| mae_meanfour | 24.2 |
| mape_meanfour | 18.1 |
| mae_meanmonth | 23.9 |
| mape_meanmonth | 18.0 |
| mae_glm | 19.9 |
| mape_glm | 15.1 |
| mae_poisson_floor | 9.4 |
| d_glm_meanfour | -4.3 |
| d_glm_meanfour_ci | -4.3 (95% CI -7.0 to -1.5) |
| n_pairs | 496 |
| n_rej_fisher | 1 |
| n_rej_perm | 0 |
| n_p_nominal | 114 |
| expected_nominal | 25 |
| n_rules_support | 26 |
| n_rules_lift | 13 |
| max_lift | 1.50 |
| min_lift | 0.66 |
| max_lift_null_p | 0.77 |
| null_lift_mean | 1.099 |
| obs_lift_mean | 1.092 |
| lift_sd_obs | 0.116 |
| lift_sd_null | 0.112 |
| ks_p | 0.00 |
| runtime_min | 0.2 |
