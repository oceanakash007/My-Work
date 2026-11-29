# Technical report 007: pharmacy use in Vietnam

## Question

Who uses pharmacies in Vietnam, and do the answers change once we account for
the fact that people live in communes that differ in access?

## Data

27,765 individuals, 194 communes, 1997 Vietnam Living Standards Survey.
Outcome: number of direct pharmacy visits. Covariates: insurance, illness
count and days, injury, limited-activity days, household expenditure (log),
age, sex, marital status, education.

## Results

| | Estimate |
|---|---|
| Overdispersion test | α = 1.32, t = 9.3 |
| SE inflation from clustering | median 2.96, max 4.41 |
| Commune random-intercept SD | 0.62 (rate ratio 2.31 across the IQR) |
| Insurance, fixed-effects IRR | 0.85 (0.77–0.93) |
| Illness (per illness), fixed-effects IRR | 1.78 (1.71–1.86) |
| Household expenditure, within communes | 0.89 (0.82–0.97) |
| Household expenditure, between communes | 1.42 (1.20–1.68), P < 0.001 for difference |

Poisson under-predicts zeros; negative binomial fits zeros but over-predicts
6+ visits. Conditional-mean estimates with robust errors are preferred.

## What this means

Within a commune, households with more resources probably substitute formal
care for pharmacy visits; between communes, wealth probably brings more
pharmacies. Pooled regressions blur these into one misleading number.

## Limitations

No survey weights or strata; expenditure variable's documentation is
inconsistent with its values; data from 1997; associations, not causal effects.
