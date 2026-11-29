# Report · 032 Global GDP growth forecasting

| Model | MAE (pp) | 95% CI |
|---|---|---|
| Random walk | 3.09 | 2.80–3.39 |
| Country mean | 3.15 | 2.92–3.38 |
| Country AR(1) | 2.85 | 2.62–3.11 |
| Pooled panel AR | 2.87 | 2.62–3.13 |
| Pooled LightGBM | 2.69 | 2.44–2.95 |
| Combination | 2.72 | 2.48–2.98 |

LightGBM vs mean −0.46 (−0.56, −0.35), DM −7.31. 2009: MAE 4.47 (combination), bias +3.70.
Limitations: revised data, few annual predictors, untuned models.
