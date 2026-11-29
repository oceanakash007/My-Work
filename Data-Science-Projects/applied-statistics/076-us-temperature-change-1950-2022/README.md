# 076 · Two years, 26 stations: US temperature change between 1950 and 2022

GHCN-Daily extract with only 1950 and 2022. Paired station changes in mean Tmax/Tmin, exceedances of 1950
percentiles, sign tests, geography — framed around signal vs single-year noise.

**Real data** (R `openintro::us_temperature`). `make run` ~2 seconds.

## Main findings

- Tmin +0.66 °C (0.12–1.16), warmer at 18/25 stations; Tmax +0.35 °C (−0.28–0.99), not significant.
- 15% of 2022 days exceeded the 1950 station p90 of Tmax (10% expected).
- Large station-to-station spread (SD 1.4 °C); two years cannot estimate trends.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p076/compare.py` | Paired station comparison |
| `src/p076/pipeline.py` | Summaries, tests, geography, figure |
| `tests/` | Detects a planted shift |
| `paper/` | Manuscript |
