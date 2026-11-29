# 071 · Predicting Atlantic tropical cyclone intensity change from tracks alone

14,753 six-hourly cases from 631 storms (1975–2024); train ≤2012, test 2013–2024. Persistence, trend
persistence, linear regression, LightGBM; rapid-intensification (≥30 kt/24 h) probability forecasts.

**Real data** (R `dplyr::storms`, NOAA HURDAT2 subset). `make run` ~10 seconds.

## Main findings

- MAE: persistence 11.41 kt, linear 10.49, LightGBM 8.77 (23% skill; −1.72 vs linear).
- RI cases still poorly forecast (MAE 26.9 kt).
- RI probabilities: AUC 0.86 but Brier skill 10%; detects 16% at P ≥ 0.3 with 61% false alarms.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p071/tracks.py` | Past-only features and 24-h targets per storm |
| `src/p071/pipeline.py` | Regression and RI models, verification, figure |
| `tests/` | No look-ahead in features; correct target alignment |
| `paper/` | Manuscript |
