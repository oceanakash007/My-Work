# 055 · Racial disparities in Minneapolis police stops, 2017: searches and a veil-of-darkness test

51,920 stops; 33,833 with officer-recorded race. Raw and neighbourhood-adjusted search rates by race;
veil-of-darkness test on 3,906 inter-twilight traffic stops using computed sunset/civil-dusk times (NOAA algorithm).

**Real data** (R `carData::MplsStops` via Rdatasets). `make run` ~10 seconds.

## Main findings

- Search rates: Native American 31.3%, Black 22.2%, White 8.8%, East African 8.7%.
- Adjusted OR vs White: Black 1.92 (1.77–2.09), Native American 2.93 (2.54–3.38).
- Veil of darkness: OR (dark vs light) 0.89 (0.76–1.04) — direction consistent with bias in stop decisions, but not significant.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p055/sun.py` | Sunset and civil dusk (NOAA approximation) |
| `src/p055/pipeline.py` | Data audit, search models, veil-of-darkness models, figure |
| `tests/` | Sunset times for Minneapolis solstices; twilight length |
| `paper/` | Manuscript |
