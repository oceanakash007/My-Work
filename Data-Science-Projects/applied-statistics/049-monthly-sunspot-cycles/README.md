# 049 · How far ahead can the sunspot cycle be forecast?

Annual sunspot numbers 1749–1983, 73 origins (1900–1972) × horizons 1–11 years.
Climatology, naive, **cycle naive (11 years earlier)**, AR (AIC), harmonic + AR(2), NNAR, analog, combination.
Block-bootstrap skill intervals.

**Real data** (version-1 monthly sunspots, jbrownlee/Datasets on GitHub). `make run` ~2 minutes.

## Main findings (benchmarks matter)

- vs climatology: AR/NNAR/combination ~46% skill, still +40% at 11 years …
- … but the cycle benchmark alone has +39%. vs cycle naive: +51% at 1 year, +12% (CI −25 to +49) at 5, −6% at 11.
- NNAR ≡ AR (difference −0.1, −1.0 to +0.9). All methods badly under-forecast the record 1957 maximum.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p049/models.py` | Climatology, naive, AR-AIC, harmonic+AR(2), NNAR ensemble, analog |
| `src/p049/pipeline.py` | Rolling origins, MAE/skill, moving-block bootstrap, figures |
| `tests/` | Models on synthetic cycles; analog exactness |
| `paper/` | Manuscript |
