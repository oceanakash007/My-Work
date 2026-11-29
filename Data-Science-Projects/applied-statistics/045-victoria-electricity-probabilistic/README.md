# 045 · Day-ahead probabilistic electricity demand forecasting for Victoria (2014 test year)

Half-hourly demand, 19 quantiles, trained 2012–2013 and evaluated on all of 2014: seasonal naive +
empirical quantiles, spline quantile regression, LightGBM quantile — each with **observed** temperature
(oracle) and **persistence** temperature (yesterday's), to bound the value of weather forecasts.

**Real data** (R `tsibbledata::vic_elec` via Rdatasets). `make run` takes ~9 minutes.

## Main findings (sharp ≠ reliable)

- LightGBM (observed temp.) best quantile score 0.0511 GW (63% skill), but 90% intervals cover only 79%.
- Quantile regression intervals near nominal (89%).
- Persistence temperature costs LightGBM +60% quantile score overall, +214% on hot days.
- On the 10 hot days QR beats LightGBM; during the record Jan 2014 heatwave (43.2 °C, beyond training range) trees could not extrapolate.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p045/prob.py` | Pinball loss, coverage, quantile sorting, day-ahead features without look-ahead |
| `src/p045/pipeline.py` | Models × temperature scenarios, evaluation, calibration, heatwave figure |
| `tests/` | Scoring-rule properties and no-look-ahead features |
| `paper/` | Manuscript |
