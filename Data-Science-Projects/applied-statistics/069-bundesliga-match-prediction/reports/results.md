### Out-of-sample accuracy for 2,754 Bundesliga matches, 2000-2008

| Method | RPS | Log loss | Accuracy (%) | Mean P(draw) |
|---|---|---|---|---|
| Base rates | 0.2240 | 1.0523 | 48.2 | 0.254 |
| Elo (ordered logit) | 0.2084 | 1.0106 | 51.6 | 0.290 |
| Independent Poisson | 0.2145 | 1.0489 | 50.1 | 0.231 |
| Dixon-Coles | 0.2146 | 1.0518 | 50.3 | 0.245 |

_Ranked probability score (lower is better). Models refitted before each round using only earlier matches._

### Key quantities

| Quantity | Value |
|---|---|
| n_matches | 14,018 |
| first_year | 1963 |
| last_year | 2008 |
| rho_last | -0.014 |
| n_test | 2,754 |
| pct_home | 48 |
| pct_draw | 25 |
| rps_base | 0.2240 |
| acc_base | 48.2 |
| ll_base | 1.052 |
| rps_elo | 0.2084 |
| acc_elo | 51.6 |
| ll_elo | 1.011 |
| rps_pois | 0.2145 |
| acc_pois | 50.1 |
| ll_pois | 1.049 |
| rps_dc | 0.2146 |
| acc_dc | 50.3 |
| ll_dc | 1.052 |
| d_dc_pois | +0.0001 |
| d_dc_pois_ci | +0.0001 (95% CI -0.0000 to +0.0003) |
| d_dc_elo | +0.0062 |
| d_dc_elo_ci | +0.0062 (95% CI +0.0034 to +0.0088) |
| d_elo_base | -0.0155 |
| d_elo_base_ci | -0.0155 (95% CI -0.0191 to -0.0117) |
| skill_dc | 4.2 |
| draw_pred_range | 0.17-0.32 |
| draw_obs_range | 0.21-0.26 |
| runtime_min | 0.2 |
