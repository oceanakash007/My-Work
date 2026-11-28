# 042 · Hierarchical & grouped reconciliation of Australian domestic tourism (425 series)

Quarterly overnight trips 1998–2017, grouped as total / state / purpose / state×purpose /
region / region×purpose (304 bottom series). Damped ETS base forecasts (sqrt scale) for every
series, 3 origins × 8 quarters, reconciled by bottom-up, top-down, OLS, WLS (structural) and
MinT with a Schäfer–Strimmer shrinkage covariance.

**Real data** (R `tsibble::tourism` via Rdatasets). `make run` takes ~1 minute.

## Main findings (reconciliation helps the bottom, hurts the top here)

- Level-averaged MASE: **OLS 1.392** < base 1.450 < MinT 1.595 < WLS 1.614 < top-down 1.722 < bottom-up 2.150.
- MinT gives the best bottom-level forecasts (0.950 vs 1.016) but worse totals (2.506 vs 1.895).
- Likely cause: square-root back-transform without bias correction biases summed bottom forecasts.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p042/hts.py` | Summing matrix, ETS base forecasts, reconciliation (BU, TD, OLS/WLS/MinT), shrinkage covariance |
| `src/p042/pipeline.py` | Grouped structure, rolling origins, level-wise MASE, figure |
| `tests/` | Coherence of reconciled forecasts, shrinkage properties |
| `paper/` | Manuscript |
