# 036 · Swedish motorcycle insurance tariff with credibility for sparse cells

Ohlsson & Johansson's Wasa motorcycle case (64,548 records, 65,237 policy-years,
697 claims). Poisson/gamma GLM tariff on 4,932 rating cells, and a cross-validated
test of zone × class interaction corrections with and without Bühlmann–Straub credibility.

**Real data** (R `insuranceData::dataOhlsson` via Rdatasets). `make run` takes ~5 s.

## Main findings

- Pure-premium relativities: zone 1 ×4.9, vehicles 0–1 years ×10.2, owners 18–24 ×2.8 (frequency ×5.4).
- 90% of rating cells have no claims; zone 7 severity rests on 1 claim (log SE 1.23).
- Raw zone × class corrections worsen CV deviance by +366; credibility-weighted
  corrections change it by only +1.5 (credibility factors ≈ 0): main effects suffice.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p036/tariff.py` | Rating classes, cell aggregation, GLM design, frequency/severity GLMs, Bühlmann–Straub, deviance |
| `src/p036/pipeline.py` | Tariff table, cross-validation, relativity figure |
| `tests/` | Class bins; credibility shrinkage beats raw ratios |
| `paper/` | Manuscript |
