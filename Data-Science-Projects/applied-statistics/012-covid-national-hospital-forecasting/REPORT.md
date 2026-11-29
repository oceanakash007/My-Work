# Report · 012 COVID-19 national hospital occupancy forecasting

## Question
Does a global gradient-boosting model improve two-week-ahead national hospital
occupancy forecasts over persistence, where do the gains come from, and are
its intervals calibrated?

## Data
Our World in Data COVID-19 dataset. Countries with ≥600 daily occupancy
reports (31; UK nations replaced by the UK total), aggregated to Monday weeks.
Target: log(1 + occupancy per million) two weeks ahead.

## Design
- 23 rolling origins every 4 weeks (Jul 2021 – Mar 2023); training uses only
  targets observed by the origin.
- Models: naive, damped trend, global ridge, global LightGBM (fixed
  hyperparameters), quantile LightGBM for 80% intervals.
- Inference: bootstrap over forecast weeks; Diebold–Mariano on weekly MAE.

## Results

| Model | MAE (log) | 95% CI | WAPE |
|---|---|---|---|
| Naive | 0.299 | 0.284–0.314 | 26.2% |
| Damped trend | 0.248 | 0.232–0.263 | 22.2% |
| Ridge (global) | 0.216 | 0.204–0.228 | 18.5% |
| LightGBM (global) | 0.189 | 0.179–0.200 | 15.0% |

| Phase | Share | Naive | LightGBM |
|---|---|---|---|
| Sharp rise | 28% | 0.492 | 0.229 |
| Stable | 45% | 0.098 | 0.140 |
| Sharp fall | 27% | 0.435 | 0.229 |

80% interval coverage: 71.2% overall (stable 80%, rising 66%, falling 62%).

## Interpretation
Global models learn the lag from case growth to occupancy across many waves.
Persistence is still best when nothing is changing; a phase-aware ensemble
and conformal interval recalibration are the obvious next steps.

## Limitations
Revised data, not real-time vintages; heterogeneous occupancy definitions;
mainly high-income countries; testing decline weakens case predictors in 2022–23;
single horizon.
