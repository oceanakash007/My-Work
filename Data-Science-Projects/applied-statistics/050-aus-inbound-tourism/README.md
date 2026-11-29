# 050 · Visitor arrivals to Australia: seasonality, Lunar New Year effects and forecasting

19 source markets (monthly, 2005–2019; 2020 excluded for COVID-19). STL seasonal/trend strength,
market-specific Lunar New Year (Spring Festival) effects via airline SARIMA + moving-holiday regressor,
and 12-month-ahead forecasts from 4 origins.

**Real data** (R `fpp3::aus_inbound` via Rdatasets; festival dates from `holidays`). `make run` < 1 minute.

## Main findings

- LNY effect: Hong Kong +61%, China +49%, Singapore +36%, Malaysia +30%; **South Korea −11%**; Western markets ≈ 0.
- China's January share of Jan+Feb arrivals tracks festival timing (r = 0.96).
- Regressor cuts Jan–Feb MASE in LNY markets 1.323 → 0.817 (−0.507, −0.959 to −0.086); no change elsewhere (placebo).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p050/calendar.py` | Spring Festival dates and monthly window-share regressor |
| `src/p050/pipeline.py` | STL features, LNY effects, rolling forecasts, bootstrap, figure |
| `tests/` | Known festival dates; regressor splits Jan/Feb correctly |
| `paper/` | Manuscript |
