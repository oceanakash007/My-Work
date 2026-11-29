# Report · 023 LaLonde benchmark

Benchmark (experiment): $1,794 (632–3,181). Unadjusted CPS: −$8,498.

| Estimator | LaLonde | LaLonde trimmed | DW | DW trimmed |
|---|---|---|---|---|
| Regression | 699 | 1,653 | 1,402 | 2,000 |
| PSM | 2,011 | 1,881 | 1,932 | 2,845 |
| IPW | 503 | 1,571 | 1,009 | 2,417 |
| AIPW | 1,245 | 1,693 | 1,423 | 2,017 |
| Entropy | 1,271 | 1,681 | 1,433 | 2,027 |

- 92% of CPS men have propensity < 0.01; trimming keeps 138 treated / 236 controls.
- Trimmed experimental benchmarks: $1,863 (LaLonde PS), $2,479 (DW PS).

Interpretation: adjustment for prior earnings + overlap handling recovers the
benchmark approximately; the benchmark's imprecision makes this a weak test.
