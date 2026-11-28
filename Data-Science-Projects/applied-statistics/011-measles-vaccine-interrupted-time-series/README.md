# 011 · The 1963 measles vaccine: interrupted time series with control diseases

State-by-year reported cases from Project Tycho (US, 1928–1980). Estimates the
fall in measles after vaccine licensure in 1963 with negative binomial
segmented regression, and tests the method on a **positive control** (polio,
vaccine 1955) and a **negative control** (pertussis at 1963).

**Real data** (R `dslabs` package via Rdatasets). Every number is produced by `make run`.

## Main findings

- Measles incidence vs projection: **0.34** (0.28–0.41) at 2 years and
  **0.22** (0.18–0.27) at 5 years after licensure.
- About **1.5 million** reported cases averted in 1965–1969 (95% CI 0.9–2.0).
- Polio (positive control) falls to 0.02 of projection at 5 years, as expected.
- **The negative control caught a flawed method:** with a linear trend over
  the full pre-period, pertussis shows a spurious 63% "drop" at 1963
  (rate ratio 0.37). Only a ±12-year window passes, and even it fails at 10
  years. So the paper reports short-horizon effects only.

## Run it

```bash
make install && make run && make test && make paper     # run takes under a minute
```

## Layout

| Path | Content |
|---|---|
| `src/p011/its.py` | Data preparation, segmented NB model with state fixed effects, counterfactual prediction, rate ratios |
| `src/p011/pipeline.py` | Specification search judged by the negative control, effects, cases averted, figures |
| `tests/` | Recovery of a known level change; no false effect with a correct trend |
| `paper/` | Manuscript |
