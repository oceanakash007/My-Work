# 035 · Motor insurance pricing: GLM vs gradient boosting

67,856 one-year Australian vehicle policies (de Jong & Heller). Frequency ×
severity GLM, Tweedie GLM, Tweedie LightGBM, and a LightGBM-frequency hybrid,
compared out of sample by Gini, calibration, lift and deviance.

**Real data** (R `insuranceData::dataCar` via Rdatasets). `make run` takes ~3 minutes.

## Main findings (a "boosting doesn't help here" result)

- Gini: freq–sev GLM 0.082, Tweedie GLM 0.081, Tweedie LightGBM 0.070, hybrid 0.067
  (GBM − GLM −0.011, CI −0.085 to +0.062).
- Frequency deviance: null 0.3660, GLM 0.3652, GBM 0.3648 — almost no signal.
- Tweedie LightGBM under-predicts total losses (A/E 0.89); GLMs 1.02.
- GLM relativities: youngest drivers ×1.28, coupes ×1.42, utes ×0.75.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p035/pricing.py` | Preparation, GLM design with fixed references, frequency/severity GLMs, Gini, lift |
| `src/p035/pipeline.py` | Split, four models, bootstrap Gini, deviance, relativities, lift figure |
| `tests/` | Relativity recovery, Gini properties, lift bins |
| `paper/` | Manuscript |
