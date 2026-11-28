### Mean MASE by level of the hierarchy (3 origins, horizons 1-8 quarters)

| Method | Total (1) | State (8) | Purpose (4) | State x purpose (32) | Region (76) | Region x purpose (304) | Average over levels |
|---|---|---|---|---|---|---|---|
| Base (incoherent) | 1.895 | 1.675 | 1.577 | 1.332 | 1.206 | 1.016 | 1.450 |
| Bottom-up | 3.712 | 2.354 | 2.849 | 1.654 | 1.317 | 1.016 | 2.150 |
| Top-down (historical proportions) | 1.895 | 1.964 | 2.294 | 1.672 | 1.394 | 1.111 | 1.722 |
| OLS | 1.982 | 1.514 | 1.525 | 1.208 | 1.069 | 1.053 | 1.392 |
| WLS (structural) | 2.600 | 1.781 | 1.923 | 1.288 | 1.091 | 1.001 | 1.614 |
| MinT (shrinkage) | 2.506 | 1.772 | 1.938 | 1.313 | 1.093 | 0.950 | 1.595 |

_Number of series per level in parentheses. Base forecasts are additive damped ETS on the square-root scale for every series._

### Key quantities

| Quantity | Value |
|---|---|
| n_bottom | 304 |
| n_total | 425 |
| n_quarters | 80 |
| pct_zero_bottom | 6.4 |
| lambda_2013 Q4 | 0.79 |
| lambda_2014 Q4 | 0.75 |
| lambda_2015 Q4 | 0.73 |
| avg_base | 1.450 |
| tot_base | 1.895 |
| bot_base | 1.016 |
| avg_bu | 2.150 |
| tot_bu | 3.712 |
| bot_bu | 1.016 |
| avg_td | 1.722 |
| tot_td | 1.895 |
| bot_td | 1.111 |
| avg_ols | 1.392 |
| tot_ols | 1.982 |
| bot_ols | 1.053 |
| avg_wls | 1.614 |
| tot_wls | 2.600 |
| bot_wls | 1.001 |
| avg_mint | 1.595 |
| tot_mint | 2.506 |
| bot_mint | 0.950 |
| best_avg | OLS |
| mint_levels_better | 3 |
| base_incoherence | 1,836 |
| runtime_min | 1.0 |
