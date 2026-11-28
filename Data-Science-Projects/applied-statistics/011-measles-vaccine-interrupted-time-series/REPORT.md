# Technical report 011: measles vaccine, interrupted time series

## Question

How much did reported measles fall after the 1963 vaccine, and can the
interrupted time-series method be trusted to measure it?

## Data

Project Tycho annual reported cases by state; measles 1928–1980 (2,572
state-years, 51 jurisdictions); polio 1928–1968; pertussis 1938–1980.

## Method

Negative binomial segmented regression with state fixed effects, exposure
offset, two-year phase-in excluded, state-clustered errors. Four trend
specifications; primary = the simplest that passes the pertussis negative
control. Cases averted over five years with a state bootstrap.

## Results

| Pertussis "effect" at 5 years (should be 1) | Rate ratio |
|---|---|
| Full period, linear | 0.37 (0.23–0.59) — fails |
| Full period, quadratic | 0.30 (0.14–0.63) — fails |
| ±12 years, linear | 0.45 (0.17–1.18) — passes |
| ±12 years, quadratic | unstable |

Primary model: measles 0.34 at 2 years, 0.22 at 5 years, 0.11 at 10 years;
polio 0.02 at 5 years; 1.5 million reported measles cases averted 1965–69.

## What this means

The vaccine's effect is large and robust over five years. The common
full-period linear ITS would have "found" an effect on pertussis that never
happened. Use negative controls; keep projections short.

## Limitations

Reported cases only (under-reporting); annual data; gradual uptake after
1963; specification chosen using the negative control.
