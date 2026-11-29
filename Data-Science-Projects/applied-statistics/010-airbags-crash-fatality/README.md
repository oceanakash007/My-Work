# 010 · Airbags and crash deaths: confounding, positivity and collider bias

26,004 front-seat occupants of towed vehicles in US crashes, 1997–2002
(NASS CDS public extract; 1,180 deaths). Revisits the published "Who wants
airbags?" debate by showing how each analytic choice moves the estimate.

**Real data** (R `DAAG` package via Rdatasets). Every number is produced by `make run`.

## Main findings (odds ratio for death, airbag vs none, survey-weighted)

| Adjustment | OR (95% CI) |
|---|---|
| Crude | 0.54 (0.43–0.68) |
| + seatbelt, impact speed | 1.07 (0.90–1.27) |
| + crash direction, occupant | 0.99 (0.80–1.23) |
| + vehicle model year | 0.72 (0.50–1.04) |

- **Positivity:** model year nearly determines airbag fitment; 30.8% of
  propensity scores are outside [0.01, 0.99]. A doubly robust estimator on all
  vehicles is unstable (RR 1.83, 0.56–3.88).
- **Overlap population** (model years 1990–1994): regression OR 0.69
  (0.43–1.09) and doubly robust RR 0.75 (0.50–1.13) agree.
- **Collider bias:** adjusting for deployment gives a spurious OR of 0.46.

## Run it

```bash
make install && make run && make test && make paper     # run takes about 2 minutes
```

## Layout

| Path | Content |
|---|---|
| `src/p010/analysis.py` | Data prep, PSU from caseid, weighted logit with PSU-clustered SEs, Kish design effect, E-value, survey-weighted AIPW, overlap years |
| `src/p010/pipeline.py` | Progressive adjustment, sensitivity, collider demo, positivity, figures |
| `tests/` | Recovery of a known OR, E-value and design effect formulas, overlap selection |
| `paper/` | Manuscript |
