# Fraud detection on mobile-money transactions (PaySim)

A leakage-aware, cost-sensitive fraud detection pipeline: from the raw 6.3M-row
transaction log to a tested real-time scoring API. One command reproduces every
number and figure.

> **Status of the results.** The code has been run end to end on a synthetic
> sample with the PaySim schema, and all tests pass. It has **not** yet been run
> on the real PaySim file. The numbers under `reports/` from the sample prove the
> code works; they are not findings. See [REPORT.md](REPORT.md).

## What you get

| Piece | Where | What it does |
|---|---|---|
| Data loading | `src/fraud/data.py` | Typed CSV load, schema checks, parquet cache, synthetic sample generator |
| Features | `src/fraud/features.py` | Pre-authorisation vs post-hoc feature sets, causal account history |
| Split | `src/fraud/split.py` | Chronological train / validation / test on whole hours |
| Models | `src/fraud/models.py` | Two rule baselines, logistic regression, LightGBM with early stopping |
| Evaluation | `src/fraud/evaluate.py` | PR-AUC with bootstrap CI, recall at an alert budget, cost-optimal threshold |
| Pipeline | `src/fraud/pipeline.py` | Runs everything, writes metrics, figures and the model bundle |
| API | `src/fraud/serve.py` | FastAPI `/score` endpoint using the same feature code as training |
| Tests | `tests/` | Leakage, split, cost and API tests |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install        # pip install -e ".[dev]"
make sample         # 300k synthetic rows -> data/paysim_sample.csv
make run            # full pipeline, about 20 seconds on the sample
make test           # 7 tests
```

## Run on the real data

1. Download `PS_20174392719_1491204439457_log.csv` from
   <https://www.kaggle.com/datasets/ealaxi/paysim1> into `data/`.
2. In `config.yaml`, set `data.raw_path` to that file.
3. Set `cost.fp_review_cost` to the real cost of one false alert (see below).
4. `make run`

Expect roughly 6.36M rows, about 1.5 to 3 GB of RAM, and a run time of some
minutes on a laptop (not measured yet; the sample run does not predict it).
The first run writes a parquet cache so later runs load quickly.

## Outputs

| File | Content |
|---|---|
| `reports/results.md` | Results table, generated from the run (never typed by hand) |
| `reports/metrics.json` | Every metric, split size, threshold and the runtime |
| `reports/figures/*.png` | Precision-recall curves, cost by threshold, feature importance |
| `reports/config_used.yaml` | Exact configuration of the run |
| `models/model.joblib` | Model, feature list, chosen threshold, version |

## Score a transaction

```bash
make serve
curl -X POST localhost:8000/score -H 'content-type: application/json' -d '{
  "step": 10, "type": "TRANSFER", "amount": 181000,
  "nameOrig": "C1305486145", "nameDest": "C553264065",
  "oldbalanceOrg": 181000, "oldbalanceDest": 0}'
# {"fraud_score": ..., "threshold": ..., "alert": true|false, "model_version": "1.0.0"}
```

The API accepts only fields known before the transaction executes. The four
account-history fields (`dest_prior_count`, `dest_prior_amount`,
`orig_prior_count`, `orig_prior_amount`) are optional and default to zero; in
production they should come from a feature store.

## Design decisions that matter

- **Time-based split.** A random split lets the model learn from the future and
  inflates every metric. Train, validation and test are consecutive periods.
- **Two feature sets.** `newbalanceOrig` and `newbalanceDest` exist only after
  the transaction. The deployable model never sees them; a separate "post-hoc"
  model is trained only to measure how much they would have inflated results.
- **PR-AUC, not accuracy or ROC-AUC.** With about 1 fraud per 1,000
  transactions, accuracy and ROC-AUC look excellent for useless models.
- **Threshold from costs, chosen on validation.** A missed fraud costs its
  amount; a false alert costs `fp_review_cost`. The test set is touched once.
- **`fp_review_cost` is a placeholder (500).** It drives the operating point, so
  replace it with the business's figure. The pipeline reports results at 50, 500
  and 5,000 so you can see how much the answer depends on it.

## Configuration

Everything is in `config.yaml`: paths, split fractions, model hyper-parameters,
cost assumptions, bootstrap size, alert budget and the random seed (42).

## Data and licence notes

PaySim is a simulator output published by Lopez-Rojas, Elmir and Axelsson
(2016), calibrated on a private mobile-money log. Check the Kaggle page for the
licence before commercial use. The data files are not included in this
repository.
