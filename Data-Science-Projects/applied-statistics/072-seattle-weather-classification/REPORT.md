# Report · 072 Seattle weather

| Model | CV acc | 2015 acc | 2015 balanced |
|---|---|---|---|
| Rule | 84.9 | 83.8 | 50.0 |
| Logistic | 84.9 | 83.6 | 49.8 |
| LightGBM | 84.7 | 82.2 | 50.3 |

LightGBM fog recall 8% (90% labelled sun). Label regime shift across years (p ≈ 5e-19).
