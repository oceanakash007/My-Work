# Report · 071 Hurricane intensity

| Model | MAE | RMSE | MAE (RI cases) |
|---|---|---|---|
| Persistence | 11.41 | – | 38.1 |
| Trend persistence | 11.50 | 17.24 | 29.1 |
| Linear | 10.49 | 14.68 | 35.0 |
| LightGBM | 8.77 | 12.46 | 26.9 |

RI (4.2% of test): logistic AUC 0.82 / BSS 6%; LightGBM AUC 0.86 / BSS 10%. Top features: longitude, latitude.
