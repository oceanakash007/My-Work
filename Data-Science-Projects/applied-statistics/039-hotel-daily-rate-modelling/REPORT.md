# Report · 039 Hotel daily rates

| Model | MAE (EUR) | 95% CI | MAPE |
|---|---|---|---|
| Last year's rate ×1.10 | 39.09 | 36.63–41.25 | 27.7% |
| Ridge | 21.25 | 19.73–22.90 | 15.1% |
| LightGBM | 18.58 | 16.98–20.11 | 13.1% |
| LightGBM + leaky fields | 18.35 | 16.79–19.79 | 12.9% |

Random split MAE 9.40 (MAPE 9.3%). GBM − ridge −2.67 (−3.40, −1.99).
