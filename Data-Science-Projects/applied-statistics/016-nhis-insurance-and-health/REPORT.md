# Report · 016 Health insurance and self-rated health (NHIS 2009)

## Question
How much of the self-rated health advantage of insured married adults survives
adjustment, and how robust is the remainder?

## Data
18,790 married adults aged 26–59 (9,395 husbands, 9,395 wives); survey-weighted.
Income has 8 bracket values and is top-coded (34% at the top).

## Results (health index difference, insured − uninsured)

| Estimator | Husbands | Wives |
|---|---|---|
| Unadjusted | 0.313 (0.249–0.383) | 0.394 (0.322–0.460) |
| Regression | −0.036 (−0.110–0.040) | 0.052 (−0.019–0.121) |
| IPW | 0.072 (−0.039–0.177) | 0.140 (0.015–0.264) |
| AIPW | 0.031 (−0.074–0.132) | 0.127 (0.006–0.238) |
| Entropy balancing | 0.018 (−0.083–0.107) | 0.130 (−0.011–0.233) |

- Balance: max |SMD| 1.42 before, 0.14 after IPW.
- Oster (R²max = 1.3 R̃²): β* = −0.151 (husbands), −0.069 (wives); δ for zero (wives) 0.43.
- Very good/excellent health: +9.6 pp (3.2–17.0) wives, +5.1 pp (−0.1–10.8) husbands.

## Interpretation
Selection on socioeconomic status explains most of the gap; the remainder is
small, estimator-dependent and fragile, consistent with randomised evidence.

## Limitations
Cross-sectional, possible reverse causation, no design variables for variance,
bracketed income, coarse outcome, married adults only.
