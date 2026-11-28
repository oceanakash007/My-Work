# 001 · Breast cancer recurrence model: development and external validation

Develops models for 5-year recurrence-free survival in node-positive breast
cancer on the **Rotterdam tumour bank** (1,546 patients, 965 events) and
validates them, unchanged, on the **German Breast Cancer Study Group** trial
(686 patients, 299 events). Compares a Cox model, a ridge-penalised Cox model
and a random survival forest on discrimination, calibration and net benefit.

**Results are from real data.** Every number in `reports/` and in the paper is
produced by `make run` from the public datasets.

## Main findings

| Model | Uno C (5 y), GBSG | O/E (5 y) | Calibration slope |
|---|---|---|---|
| Nodes only (Cox) | 0.644 (0.614-0.674) | 0.928 | 1.022 |
| Cox, 9 predictors | 0.688 (0.659-0.717) | 1.045 | 1.106 |
| Ridge Cox | 0.688 (0.659-0.717) | 1.026 | 1.272 |
| Random survival forest | 0.682 (0.656-0.711) | 0.999 | 1.201 |

- The Cox model transported well: discrimination in GBSG matched its
  optimism-corrected internal value, and calibration was good.
- The random survival forest was not better (paired difference in Uno C
  -0.006, 95% CI -0.018 to 0.008).
- Ridge penalisation chosen by cross-validated concordance made external
  predictions too moderate (calibration slope 1.27, CI excludes 1).

Full tables with intervals: `reports/results.md`. Manuscript: `paper/main.pdf`.

## Run it

```bash
make install     # installs the shared core (../core) and this project
make run         # downloads data, fits, validates, writes reports/ and paper/generated/ (~3 min)
make test        # 7 tests
make paper       # compiles paper/main.pdf (needs a LaTeX installation with latexmk)
```

## Layout

| Path | Content |
|---|---|
| `src/p001/data.py` | Cohort harmonisation: node-positive restriction, RFS definition, size bands, 7-year censoring |
| `src/p001/models.py` | Cox, ridge Cox (penalty by CV), random survival forest |
| `src/p001/validation.py` | Harrell/Uno C, time-dependent AUC, Brier/IBS, O/E, calibration slope, net benefit, optimism |
| `src/p001/pipeline.py` | End-to-end analysis; every reported number goes through `dsr.report` |
| `tests/` | Harmonisation rules by hand, coefficient recovery on simulated data, metric checks |
| `paper/` | `main.tex`, `refs.bib`; `generated/` tables and number macros come from the pipeline |
| `REPORT.md` | Technical report (shorter, practitioner-facing) |
| `data/MANIFEST.json` | URL, date and SHA-256 of every downloaded file |

## Data

- Rotterdam: `rd:survival/rotterdam`, GBSG: `rd:survival/gbsg`, from the R
  `survival` package via the Rdatasets mirror. Downloaded automatically.

## Before submitting the paper

- Fill in the author, affiliation, funding, competing interests and ethics placeholders.
- Check every reference against the original source.
- Adapt the generative-AI statement to the journal's policy.
