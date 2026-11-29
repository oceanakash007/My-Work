# Technical report 005: missing data in the Pima diabetes data

## Question

The Pima data hide missing measurements as zeros. Does it matter how we
handle them, for estimating risk factors and for prediction?

## Data

768 women, 268 with diabetes. Missing (zero): insulin 48.7%, skinfold 29.6%,
blood pressure 4.6%, BMI 1.4%, glucose 0.7%. Only 392 women are complete.

## Method

Five strategies (zeros as values, complete cases, mean imputation, mean +
missing indicator, multiple imputation with 20 imputations). Logistic model
on all eight predictors. 10 × 5-fold cross-validation for prediction, with
imputation fitted inside training folds and no outcome. Plasmode simulation:
resample the 392 complete women, impose missingness using the mechanism
estimated from the real data, 200 replications, measure bias and coverage.

## Results

| | Zeros | Complete | Mean | Indicator | MI |
|---|---|---|---|---|---|
| CV AUC | 0.829 | n/a | 0.835 | 0.832 | 0.836 |
| Simulation coverage, insulin | 70% | 83% | 76% | 78% | 97% |
| Simulation coverage, glucose | 88% | 90% | 92% | 88% | 96% |

Complete-case intervals were 1.40× wider than MI intervals on real data.

## What this means

Recode the zeros as missing and use multiple imputation for any analysis of
associations. Do not judge a missing-data strategy by predictive accuracy.

## Limitations

The simulation population is the complete cases; missingness simulated as MAR
only; small single-population dataset.
