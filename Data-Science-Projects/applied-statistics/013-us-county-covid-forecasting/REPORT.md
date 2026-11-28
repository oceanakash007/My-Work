# Report · 013 County-level COVID-19 case forecasting

## Question
How accurately can weekly county cases be forecast two weeks ahead, does a
global ML model help, and where do forecasts fail?

## Data
NYT `us-counties.csv` (2,502,832 county-days to May 2022). 3,221 counties
with ≥60 weeks; weekly counts from differenced cumulative totals, negative
corrections set to zero.

## Design
10 origins every 8 weeks (Oct 2020 – Apr 2022), training only on observed
targets. Models: naive, four-week mean, state-growth trend (capped), global
LightGBM + quantile models. Bootstrap over weeks; Diebold–Mariano.

## Results

| Model | MAE (log) | 95% CI |
|---|---|---|
| Naive | 0.681 | 0.634–0.731 |
| Four-week mean | 0.839 | 0.773–0.915 |
| State-growth trend | 0.645 | 0.610–0.689 |
| LightGBM | 0.648 | 0.605–0.698 |

- Smallest vs largest county quintile (LightGBM): 0.748 vs 0.533.
- Intermittent reporters (9.4% of forecasts): 0.774 vs 0.635.
- Omicron: 0.833; interval coverage 55% (68.6% overall).
- Bottom-up state MAE: trend 0.460, LightGBM 0.475, naive 0.504.
- Feature importance: county current + lag-1 counts ≈ 90% of gain.

## Interpretation
County counts are dominated by noise and reporting artefacts. Hierarchical
pooling (borrowing the state trend) is as good as ML; better data and
calibrated intervals matter more than model complexity.

## Limitations
Revised data snapshot; no population or testing denominators; no tuning or
reconciliation beyond bottom-up.
