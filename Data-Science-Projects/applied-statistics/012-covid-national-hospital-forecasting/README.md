# 012 · Two-week-ahead forecasting of national COVID-19 hospital occupancy

Weekly hospital occupancy per million for 31 countries (Our World in Data,
July 2021 – April 2023). A single **global LightGBM** model is compared with
naive (no-change), damped-trend and global ridge forecasts using a strict
**rolling-origin** design (23 origins, 2,586 out-of-sample forecasts).

**Real data.** Every number is produced by `make run`.

## Main findings

- Log-scale MAE: naive **0.299**, damped trend 0.248, ridge 0.216,
  LightGBM **0.189** (95% CI 0.179–0.200). WAPE 26.2% → 15.0%.
- LightGBM beat persistence in **all 31 countries** (median skill 40%;
  Diebold–Mariano −10.5).
- The gain is all at turning points: during sharp rises MAE 0.492 → 0.229, but
  in stable weeks **the naive forecast is better** (0.098 vs 0.140).
- Quantile 80% intervals cover only **71%** of outcomes, and 66% during rises,
  so the intervals need recalibration before operational use.

## Run it

```bash
make install && make run && make test && make paper     # run takes under a minute
```

## Layout

| Path | Content |
|---|---|
| `src/p012/forecast.py` | Weekly country panel, lagged features, naive and damped-trend baselines |
| `src/p012/pipeline.py` | Rolling-origin training, accuracy with week-clustered bootstrap, Diebold–Mariano, phase analysis, interval coverage, figures |
| `tests/` | Week alignment, no look-ahead in features, baselines |
| `paper/` | Manuscript |

## Caveats

Revised (not real-time) data are used, so accuracy is optimistic. Occupancy
definitions vary by country, and the sample is mostly high-income countries.
