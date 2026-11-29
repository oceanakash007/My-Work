# Technical report 006: obesity trajectories in the Muscatine study

## Question

How does obesity change through childhood, and why do two standard models
for repeated yes/no outcomes give coefficients that differ by more than two-fold?

## Data

4,856 children, up to three surveys two years apart, ages 6–18; 9,856
observations; 32.3% of planned observations missing; 36.4% of children
observed at all three surveys.

## Method

- Missing-data patterns; logistic models for missing a survey given obesity
  at the previous one.
- GEE logistic models (independence, exchangeable, AR(1)); random-intercept
  logistic model fitted by Gauss–Hermite quadrature (verified on simulated data).
- Comparison of coefficients with the theoretical attenuation factor;
  prevalence curves by age and sex; complete-case sensitivity analysis.

## Results

| | Value |
|---|---|
| Random-intercept SD | 3.62 (3.31–3.93) |
| Theoretical attenuation factor | 0.43 |
| Observed GEE/GLMM ratio, sex / age | 0.43 / 0.43 |
| OR girls vs boys at 12, marginal | 1.12 (0.98–1.29) |
| OR girls vs boys at 12, child-specific | 1.31 (0.95–1.81) |
| OR for missing survey 3 if obese at survey 2 | 1.24 (1.03–1.48) |

Prevalence (GEE) peaks near 23% in boys and 26% in girls around ages 12–14.
The population-averaged curve from the mixed model matches GEE.

## What this means

Choose the model by the question: population prevalence → marginal (GEE);
an individual child's trajectory → random effects. Never report a conditional
odds ratio as a population effect. Examine missingness rather than assume MCAR.

## Limitations

Obesity is a dichotomised 1970s definition; random intercept only (no random
slopes); missing-not-at-random cannot be excluded.
