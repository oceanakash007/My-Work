# Report · 017 Physical activity among US high school students

## Question
Which characteristics are associated with daily physical activity, and how
should a bounded, heaped 0–7 count be modelled?

## Data
YRBSS extract (openintro), 13,583 students; unweighted. Complete cases 79%.

## Model comparison (complete cases, n = 10,703)

| Model | AIC |
|---|---|
| Binomial | 62,733 |
| Beta-binomial | 41,933 |
| Proportional odds | 41,231 |

## Adjusted associations (MI, beta-binomial ORs)

| | OR (95% CI) |
|---|---|
| Female | 0.48 (0.45–0.50) |
| Grade 12 vs 9 | 0.80 (0.74–0.86) |
| Black vs White | 0.74 (0.69–0.79) |
| Hispanic vs White | 0.83 (0.78–0.88) |
| Asian vs White | 0.73 (0.63–0.84) |
| BMI per 5 kg/m² | 0.92 (0.90–0.94) |
| TV per hour | 0.96 (0.95–0.98) |
| Sleep per hour | 1.11 (1.09–1.14) |

## Interpretation
Heaping at 0 and 7 requires overdispersed or ordinal models. The sex gap is the
dominant correlate.

## Limitations
No weights/design/year; self-report; BMI not percentile-based; cross-sectional.
