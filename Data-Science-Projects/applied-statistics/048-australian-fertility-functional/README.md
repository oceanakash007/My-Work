# 048 · Functional data forecasting of age-specific fertility, Australia and its states

Single-year rates (ages 15–49), 9 regions, 1975–2022; 18 origins (1995–2012) × horizons 1–10.
Naive, age-wise random walk with drift, Lee–Carter, and Hyndman–Ullah-style FDM (4 FPCs; RWD or damped scores).

**Real data** (R `fpp3::aus_fertility` via Rdatasets). `make run` takes ~10 seconds.

## Main findings (shape forecastable, level not)

- FDM with random-walk scores: lowest MAE 5.76 vs naive 6.17 (−0.41, −0.64 to −0.19); best in 7/9 regions; gains grow with horizon.
- TFR: FDM ties naive (difference +0.000, −0.007 to +0.007).
- Lee–Carter worst at every horizon (8.51) — one component can't track level and timing.
- Damped-trend scores worse than naive (6.71).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p048/fdm.py` | Age smoothing, FPCA, RWD/damped score forecasts, Lee–Carter, TFR |
| `src/p048/pipeline.py` | Rolling origins over 9 regions, evaluation, bootstrap, figures |
| `tests/` | Exactness on linear/rank-one cases, smoothing, TFR |
| `paper/` | Manuscript |
