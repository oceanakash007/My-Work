# Report · 045 Victoria probabilistic load

| Model | Quantile score | Hot-day score | 90% cov. | 90% cov. hot | Width 90% |
|---|---|---|---|---|---|
| Seasonal naive + empirical | 0.1393 | 0.7139 | 90.4 | 32.7 | 1.593 |
| QR (observed temp.) | 0.0771 | **0.1608** | 89.3 | 69.6 | 0.829 |
| LightGBM (observed temp.) | **0.0511** | 0.1670 | 78.8 | 56.5 | 0.470 |
| QR (persistence temp.) | 0.0961 | 0.4175 | 89.3 | 63.7 | 1.024 |
| LightGBM (persistence temp.) | 0.0819 | 0.5250 | 75.9 | 25.6 | 0.589 |

LightGBM − QR (observed): −0.0261 (−0.0299 to −0.0224). Persistence − observed (LightGBM): +0.0308 (+0.0238 to +0.0390).
Caveat: no real NWP temperature forecasts; single training fit; only 10 hot days.
