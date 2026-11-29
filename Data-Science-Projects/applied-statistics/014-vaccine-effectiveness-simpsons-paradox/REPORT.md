# Report · 014 Simpson's paradox in COVID-19 case fatality

## Question
Why was crude Delta-variant case fatality higher among vaccinated people in
England, and what do age-adjusted comparisons show?

## Data
PHE Technical Briefing 20: 268,166 cases, 734 deaths, two age bands,
vaccinated (any dose) vs unvaccinated.

## Results

| | Vaccinated | Unvaccinated | Risk ratio (95% CI) |
|---|---|---|---|
| Under 50 | 0.023% | 0.033% | 0.72 (0.43–1.20) |
| 50 and over | 1.685% | 5.959% | 0.28 (0.24–0.33) |
| Crude | 0.411% | 0.167% | 2.45 (2.11–2.85) |

- Mantel–Haenszel RR 0.32 (0.28–0.38); standardised RR 0.29–0.37 by standard.
- Heterogeneity across age groups: Q = 11.6, p < 0.001.
- Decomposition of the +0.243-point crude difference: −0.555 rate, +0.798 composition.
- Bias analysis (risk doubles every 5.7 years of age): if vaccinated 50+ cases
  were 5 years older, corrected RR 0.15. E-value 6.5.
- Simulation with true RR 0.5: crude RR > 1 in 100% of runs; the paradox
  appears once more than ~5% of vaccinated cases are 50+.

## Interpretation
Age composition fully explains the crude excess. Case-based comparisons
condition on infection and understate total vaccine protection.

## Limitations
Two age bands only, partial vaccination counted as vaccinated, no comorbidity
or timing data, deaths within 28 days of a positive test regardless of cause.
