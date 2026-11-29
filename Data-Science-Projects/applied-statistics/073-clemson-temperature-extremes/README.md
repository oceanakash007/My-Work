# 073 · Warming nights and delayed warming of days at Clemson, SC, 1930–2020

33,148 days. Seasonal-anomaly quantile-regression trends (5/50/95th percentiles) for 1930–2020 and
1970–2020; quasi-Poisson trends in hot (≥95 °F) and frost (≤32 °F) days.

**Real data** (R `stevedata::clemson_temps`). `make run` ~1 minute.

## Main findings

- 1930–59 → 1991–2020: Tmax −0.68 °C, Tmin +0.88 °C, diurnal range −1.56 °C ("warming hole").
- Since 1970: median Tmax +0.25 °C/decade, Tmin +0.41; cold-tail Tmin +0.54.
- Frost days 64 → 53 per year; hot days rising since 1970 (+23%/decade) but still below the 1930s–50s.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p073/anom.py` | Harmonic day-of-year climatology |
| `src/p073/pipeline.py` | Quantile trends, extreme counts, figure |
| `tests/` | Climatology recovery |
| `paper/` | Manuscript |
