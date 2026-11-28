### Backtest of one-day 99% VaR, 1990-2018 (7,292 days; expected violation rate 1%)

| Model | Violations 99% (%) | Kupiec p 99% | Christoffersen p 99% | Tick loss 99% (x1000) | QLIKE |
|---|---|---|---|---|---|
| Historical simulation (500 days) | 1.55 | 0.000 | 0.000 | 41.32 | 1.042 |
| EWMA (RiskMetrics, normal) | 2.08 | 0.000 | 0.002 | 35.70 | 0.812 |
| GARCH(1,1), Student t | 1.54 | 0.000 | 0.131 | 34.20 | 0.789 |
| GJR-GARCH(1,1), Student t | 1.36 | 0.004 | 0.211 | 33.28 | 0.763 |
| HAR on range, filtered HS | 1.22 | 0.067 | 0.125 | 33.34 | 0.975 |

_Kupiec: unconditional coverage; Christoffersen: independence of violations. Tick loss: quantile score (lower is better). QLIKE: variance forecast loss against squared returns._

### Backtest of one-day 95% VaR (expected violation rate 5%)

| Model | Violations 95% (%) | Kupiec p 95% | Christoffersen p 95% | Tick loss 95% (x1000) |
|---|---|---|---|---|
| Historical simulation (500 days) | 5.55 | 0.033 | 0.000 | 128.53 |
| EWMA (RiskMetrics, normal) | 5.40 | 0.119 | 0.400 | 115.01 |
| GARCH(1,1), Student t | 6.16 | 0.000 | 0.285 | 115.10 |
| GJR-GARCH(1,1), Student t | 6.10 | 0.000 | 0.974 | 113.35 |
| HAR on range, filtered HS | 5.32 | 0.213 | 0.746 | 112.75 |

### Key quantities

| Quantity | Value |
|---|---|
| n_days | 17,345 |
| n_test | 7,292 |
| first_test | 1990-01-02 |
| last_test | 2018-12-07 |
| ann_vol | 15.3 |
| kurt | 27.0 |
| min_ret | -22.9 |
| min_ret_date | 1987-10-19 |
| garch_persist | 0.994 |
| gjr_gamma | 0.079 |
| gjr_alpha | 0.030 |
| nu_median | 6.8 |
| viol_hs_99 | 1.55 |
| pk_hs_99 | 0.000 |
| pc_hs_99 | 0.000 |
| tick_hs_99 | 41.32 |
| viol_hs_95 | 5.55 |
| pk_hs_95 | 0.033 |
| pc_hs_95 | 0.000 |
| tick_hs_95 | 128.53 |
| qlike_hs | 1.042 |
| viol_ewma_99 | 2.08 |
| pk_ewma_99 | 0.000 |
| pc_ewma_99 | 0.002 |
| tick_ewma_99 | 35.70 |
| viol_ewma_95 | 5.40 |
| pk_ewma_95 | 0.119 |
| pc_ewma_95 | 0.400 |
| tick_ewma_95 | 115.01 |
| qlike_ewma | 0.812 |
| viol_garch_99 | 1.54 |
| pk_garch_99 | 0.000 |
| pc_garch_99 | 0.131 |
| tick_garch_99 | 34.20 |
| viol_garch_95 | 6.16 |
| pk_garch_95 | 0.000 |
| pc_garch_95 | 0.285 |
| tick_garch_95 | 115.10 |
| qlike_garch | 0.789 |
| viol_gjr_99 | 1.36 |
| pk_gjr_99 | 0.004 |
| pc_gjr_99 | 0.211 |
| tick_gjr_99 | 33.28 |
| viol_gjr_95 | 6.10 |
| pk_gjr_95 | 0.000 |
| pc_gjr_95 | 0.974 |
| tick_gjr_95 | 113.35 |
| qlike_gjr | 0.763 |
| viol_har_99 | 1.22 |
| pk_har_99 | 0.067 |
| pc_har_99 | 0.125 |
| tick_har_99 | 33.34 |
| viol_har_95 | 5.32 |
| pk_har_95 | 0.213 |
| pc_har_95 | 0.746 |
| tick_har_95 | 112.75 |
| qlike_har | 0.975 |
| best_tick99 | GJR-GARCH(1,1), Student t |
| best_qlike | GJR-GARCH(1,1), Student t |
| crisis_viol_hs | 11.0 |
| crisis_viol_ewma | 4.1 |
| crisis_viol_garch | 2.7 |
| crisis_viol_gjr | 2.1 |
| crisis_viol_har | 3.4 |
| n_crisis | 146 |
| runtime_min | 0.1 |
