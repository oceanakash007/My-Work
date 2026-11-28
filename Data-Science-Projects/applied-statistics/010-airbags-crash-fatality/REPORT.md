# Technical report 010: airbags and crash deaths

## Question

Do airbags reduce the risk of death in crashes, according to the public NASS
crash sample, and why did published analyses of these data disagree?

## Data

26,004 front-seat occupants (1,180 deaths) of towed vehicles, 1997–2002,
with survey weights (design effect 11.8) and 27 primary sampling units.

## Method

Survey-weighted logistic regression, SEs clustered by PSU, six adjustment
steps; unweighted and weight-capped sensitivity analyses; frontal vs
non-frontal; refit with deployment (collider); propensity score overlap;
survey-weighted doubly robust estimation in all vehicles and in the overlap
model years 1990–1994; E-value.

## Results

- Crude OR 0.54; after speed adjustment 1.07; after vehicle model year 0.72 (0.50–1.04).
- Overlap population: OR 0.69 (0.43–1.09), doubly robust RR 0.75 (0.50–1.13).
- All vehicles, doubly robust: unstable (RR 1.83, 0.56–3.88) because of poor overlap.
- Conditioning on deployment: spurious OR 0.46 (0.29–0.71).

## What this means

The answer depends on vehicle age, which these data cannot separate cleanly
from airbag fitment. Within the comparable model years the estimate leans
protective but is imprecise. Matched studies of complete fatality data are
the better evidence.

## Limitations

27 PSUs; no strata; weights of uncertain accuracy; towed vehicles only;
estimated impact speed; moderate unmeasured confounding could explain the
overlap estimate.
