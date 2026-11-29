# 072 · A one-line rule matches ML: label drift in Seattle daily weather

1,461 days (2012–2015). Label audit by year, rule baseline vs multinomial logistic and LightGBM, random CV vs
2015 hold-out.

**Real data** (`vega/vega-datasets` seattle-weather.csv). `make run` ~5 seconds.

## Main findings

- Fog days 5 (2012) → 52 (2015); drizzle 31 → 7 — labels drift (χ² = 99).
- All fog/drizzle/sun days are dry; the task reduces to "did it rain".
- 2015 accuracy: rule 83.8%, logistic 83.6%, LightGBM 82.2%; balanced accuracy ≈ 50% for all.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p072/features.py` | Daily and lagged features |
| `src/p072/pipeline.py` | Label audit, models, evaluation, figure |
| `tests/` | Lag/range features |
| `paper/` | Manuscript |
