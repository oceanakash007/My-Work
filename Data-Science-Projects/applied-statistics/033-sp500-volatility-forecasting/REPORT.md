# Report · 033 S&P 500 VaR backtest

| Model | 99% viol. | Kupiec p | Christ. p | Tick ×1000 | QLIKE |
|---|---|---|---|---|---|
| HS 500d | 1.55% | 0.000 | 0.000 | 41.32 | 1.042 |
| EWMA | 2.08% | 0.000 | 0.002 | 35.70 | 0.812 |
| GARCH-t | 1.54% | 0.000 | 0.131 | 34.20 | 0.789 |
| GJR-t | 1.36% | 0.004 | 0.211 | 33.28 | 0.763 |
| HAR-range FHS | 1.22% | 0.067 | 0.125 | 33.34 | 0.975 |

GARCH persistence 0.994; ν ≈ 6.8; GJR γ 0.079 vs α 0.030. Crisis 99% violations: HS 11.0%, GJR 2.1%.
