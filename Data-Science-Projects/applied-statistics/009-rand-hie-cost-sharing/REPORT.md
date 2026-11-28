# Technical report 009: the RAND Health Insurance Experiment

## Question

When people pay part of the cost of their care, how much less care do they use?

## Data

Public-use extract: 20,190 person-years, 5,912 people, 6 sites. Plans: free
(1,980 people), 25% (1,162), 50% (385), 95% (824), individual deductible (1,561).

## Method

Linear and Poisson regressions with site and year fixed effects and baseline
covariates, standard errors clustered by person. Two-part models (logit +
gamma GLM, and logit + log-OLS with smearing) to predict mean spending under
each plan. Arc elasticity between 25% and 95% plans, bootstrap over persons.

## Results

| Outcome, vs free care | 25% | 50% | 95% | Deductible |
|---|---|---|---|---|
| Any use (pp) | −8.0 | −11.7 | −19.7 | −14.4 |
| Visits (rate ratio) | 0.77 | 0.67 | 0.65 | 0.68 |
| Predicted spending | −18% | +3% (imprecise) | −35% | −20% |

Arc elasticity −0.20 (−0.38 to −0.04).

## What this means

Cost sharing cuts use of all kinds of care, mostly by stopping people from
seeking care at all. The −0.2 elasticity holds up in the public data but is
uncertain enough that policy models should carry the uncertainty.

## Limitations

No family identifiers (randomisation unit); out-of-pocket maximums not
recorded; attrition differs by plan; 1970s population and prices.
