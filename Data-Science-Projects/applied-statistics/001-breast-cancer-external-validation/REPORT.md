# Technical report 001: a breast cancer recurrence model and its external validation

## Question

Does a recurrence-free survival model built on one breast cancer cohort work
on another, and does a machine-learning model (random survival forest) do
better than Cox regression when judged on external data?

## Data

| | Rotterdam (development) | GBSG (validation) |
|---|---|---|
| Patients (node-positive) | 1,546 | 686 |
| RFS events within 7 years | 965 (62.4%) | 299 (43.6%) |
| Grade 3 | 76.1% | 23.5% |
| Hormonal therapy | 21.9% | 35.9% |

The cohorts differ sharply. The grade difference is too large to be case mix
alone and probably reflects grading practice.

Harmonisation decisions: node-positive Rotterdam patients only (GBSG enrolled
only node-positive patients); RFS = recurrence or death; censoring at 7 years
in both; GBSG tumour size mapped to Rotterdam's three bands; grade 3 vs 1-2.

## Method

Four models developed on Rotterdam: nodes-only Cox, 9-predictor Cox, ridge Cox
(penalty by 5-fold cross-validated concordance), random survival forest (500
trees, settings fixed in advance). Each applied unchanged to GBSG. Measures:
Harrell and Uno concordance, 5-year AUC, Brier and integrated Brier score,
observed/expected ratio, calibration slope, net benefit. 95% intervals from 500
bootstrap resamples of GBSG patients; model differences on the same resamples.

## Results

| Model | Uno C (5 y) | AUC (5 y) | O/E | Calibration slope |
|---|---|---|---|---|
| Nodes only | 0.644 (0.614-0.674) | 0.671 | 0.928 | 1.022 |
| Cox | 0.688 (0.659-0.717) | 0.743 | 1.045 (0.955-1.136) | 1.106 (0.916-1.321) |
| Ridge Cox | 0.688 (0.659-0.717) | 0.742 | 1.026 | 1.272 (1.061-1.517) |
| Random survival forest | 0.682 (0.656-0.711) | 0.728 | 0.999 | 1.201 (0.979-1.465) |

- Internal (bootstrap optimism-corrected) concordance of the Cox model: 0.678.
  External: 0.688. Little was lost on transport.
- Forest minus Cox, Uno C: -0.006 (-0.018 to 0.008). No evidence of a difference.
- The ridge penalty (0.1) did not change discrimination but pushed the
  calibration slope above 1: predictions too moderate.
- Net benefit: the models only beat "treat everyone" at thresholds above about
  30%, because the 5-year risk in GBSG is about 50%.

## What this means

- For a handful of well-understood predictors, a carefully specified Cox model
  is a strong default. Claims that machine learning does better need external
  validation with calibration and paired uncertainty.
- Choosing a penalty by concordance alone can quietly damage calibration.

## Limitations

Patients treated decades ago; no HER2, Ki-67 or genomic markers; GBSG is a
trial population; hormonal therapy was randomised in GBSG only; recurrence and
death are not separated. The absolute risks should not be used clinically.

## Reproduce

`make install && make run && make test && make paper`. Every number above is in
`reports/metrics.json`.
