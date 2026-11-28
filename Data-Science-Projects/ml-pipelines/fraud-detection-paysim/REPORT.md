# Real-time fraud detection on mobile-money transactions

**Technical report, version 1.0**

## Summary

This project builds a model that scores each mobile-money transaction for fraud
before it executes, and chooses the alert threshold that minimises money lost
plus review cost.

- **What is established:** the full pipeline (data checks, features, models,
  evaluation, scoring API) runs end to end and passes 7 tests, including tests
  that the features cannot see the future or post-transaction information.
- **What is not yet established:** any performance figure on the real PaySim
  data. The code has only been run on a synthetic sample. Section 6 shows that
  run as proof the code works; Section 7 is where the real results go.
- **What the client must supply:** the cost of one false alert. The operating
  point depends on it.

## 1. Problem

A payment provider wants to stop fraudulent transfers and cash-outs. Two facts
shape the whole design:

1. **Fraud is rare.** In PaySim, about 8,200 of 6.36 million transactions are
   fraud (roughly 0.13%). A model that says "never fraud" is 99.87% accurate.
2. **Errors are not equally costly.** Missing a fraud loses the transaction
   amount. A false alert costs analyst time and annoys a customer.

So the goal is not accuracy. It is: rank transactions so fraud is at the top,
then alert at the point where total expected cost is lowest.

## 2. Data

**Source.** PaySim (Lopez-Rojas, Elmir, Axelsson, 2016), from Kaggle. It is the
output of a simulator calibrated on one month of real mobile-money logs from an
African operator. One row per transaction, 744 hourly steps (30 days).

| Column | Meaning | Available before the transaction executes? |
|---|---|---|
| `step` | Hour index | Yes |
| `type` | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER | Yes |
| `amount` | Transaction amount | Yes |
| `nameOrig`, `nameDest` | Sender and receiver ids | Yes |
| `oldbalanceOrg`, `oldbalanceDest` | Balances before | Yes |
| `newbalanceOrig`, `newbalanceDest` | Balances after | **No** |
| `isFlaggedFraud` | Incumbent rule's flag | Used only as a baseline |
| `isFraud` | Label | Target |

**Known properties to verify on load** (the pipeline prints the counts):
fraud occurs only in TRANSFER and CASH_OUT; the incumbent rule flags very few
transactions; destination balances often do not reconcile with the amount.

**Limitation.** PaySim is simulated. Results on it show that the method works on
data with this structure. They do not transfer to a live system without
re-validation on that system's own labelled data.

## 3. Method

### 3.1 Information boundary

Every feature is classified by when it becomes known.

- **Pre-authorisation** (deployable): type, amount, hour, day of week, balances
  before, amount relative to each balance, whether the transaction empties the
  account, whether the receiver is a merchant, and account history.
- **Post-hoc** (not deployable for blocking): adds balances after the
  transaction and the balance reconciliation errors.

The post-hoc model is trained only as a diagnostic. If it scores far above the
pre-authorisation model, that gap is the size of the leakage a careless analysis
would have reported as real performance.

### 3.2 Account history

For sender and receiver: number and total amount of the account's transactions
in **strictly earlier hours**. Same-hour transactions are excluded because their
order inside the hour is unknown. A test confirms that appending future rows
does not change any earlier row's features.

Fraud labels of past transactions are deliberately not used as features: in
practice fraud is confirmed days later, so using them would assume knowledge
the system does not have.

### 3.3 Split

Chronological, on whole hours: first 60% of rows to train, next 20% to
validation, last 20% to test. Validation is used for early stopping and for
choosing the threshold. The test period is used once, for the final numbers.

### 3.4 Models

| Model | Purpose |
|---|---|
| Rule: `isFlaggedFraud` | The incumbent system |
| Rule: TRANSFER or CASH_OUT that empties the account | What an analyst would write in an afternoon |
| Logistic regression, pre-authorisation features | Linear reference |
| LightGBM, pre-authorisation features | **Primary model** |
| LightGBM, pre-authorisation without history | Ablation: is the history worth building a feature store for? |
| LightGBM, post-hoc features | Leakage diagnostic |

LightGBM uses early stopping on validation PR-AUC. Classes are not re-weighted,
which keeps scores close to probabilities; the cost model sets the operating
point instead.

### 3.5 Evaluation

- **PR-AUC** (average precision) with a 95% bootstrap interval from 200
  resamples of the test period. This is the headline ranking metric.
- **Recall and precision in the top 0.5% of scores**: what an analyst team with
  a fixed review capacity would see.
- **Cost reduction** against having no detection:
  cost = amount of every missed fraud + (false-alert cost x false alerts).
  The threshold minimising this on validation is applied unchanged to test.
- **Sensitivity** of the result to the false-alert cost (50, 500, 5,000).
- ROC-AUC and Brier score are recorded for completeness; ROC-AUC is not used to
  compare models because it is insensitive at this class balance.

## 4. Reproducibility

One command (`make run`), one config file, fixed seed 42. The results table is
generated by code from `metrics.json`. The configuration used is copied next to
the outputs. Seven automated tests cover: schema, causal history (two tests),
pre-authorisation features ignoring post-transaction columns and labels,
chronological split, cost curve against brute force, and agreement between the
API score and the offline score.

## 5. Threats to validity

| Threat | Status |
|---|---|
| Temporal leakage | Addressed: chronological split, causal history, tested |
| Target leakage via post-transaction balances | Addressed: excluded from the primary model, measured by the diagnostic model |
| Threshold tuned on test | Addressed: chosen on validation only |
| Drift between periods | Partly addressed: test is the latest period; fraud rate per split is reported. One 30-day window cannot show seasonality |
| Single train/test cut | Open: intervals reflect test sampling noise, not variation across time periods. Rolling-origin evaluation would address this |
| Label quality and delay | Open: PaySim labels are simulator ground truth; real labels arrive late and incomplete |
| Cost assumption | Open: 500 per false alert is a placeholder |
| Simulated data | Open: see Section 2 |
| No hyper-parameter search | Open: defaults are reasonable, not tuned |

## 6. Code validation run (synthetic sample, not findings)

To prove the code runs without the real file, a generator produces 300,000
rows with the PaySim schema. **Its fraud patterns were invented by the author of
this code, so the model finding them shows nothing about real fraud.** The run
below shows only that every stage executes and produces sane outputs.

Split: train 180,219 rows (930 frauds), validation 59,962 (300), test 59,819
(292). Runtime about 18 seconds on 2 CPU cores.

| Model | PR-AUC (95% CI) | ROC-AUC | Recall @ top 0.5% | Precision @ top 0.5% | Cost reduction | Alerts |
|---|---|---|---|---|---|---|
| Rule: isFlaggedFraud | 0.012 (0.005-0.022) | 0.503 | 0.7% | 0.7% | 87.2% | 59,819 |
| Rule: drains account | 0.026 (0.022-0.029) | 0.841 | 2.1% | 2.0% | 87.2% | 59,819 |
| Logistic (pre-auth) | 0.506 (0.445-0.557) | 0.989 | 49.0% | 47.8% | 96.4% | 7,472 |
| LightGBM (pre-auth) | 0.748 (0.706-0.782) | 0.996 | 71.2% | 69.6% | 99.1% | 2,724 |
| LightGBM (pre-auth, no history) | 0.665 (0.612-0.718) | 0.996 | 67.5% | 65.9% | 99.1% | 3,983 |
| LightGBM (post-hoc, leaky for blocking) | 0.879 (0.847-0.910) | 0.998 | 79.8% | 77.9% | 99.3% | 1,893 |

What this run does confirm about the code:

- The pipeline behaves as designed on the two points it was built to expose.
  ROC-AUC is 0.989 to 0.998 for models whose PR-AUC ranges from 0.51 to 0.88,
  and the post-hoc model scores above the deployable one.
- For both rules, the cost-optimal action in this sample is to alert on every
  transaction (59,819 alerts). A rule gives only two choices, and the sample's
  fraud amounts are large relative to a false-alert cost of 500. This is a
  property of the cost assumption, which is why it must come from the client.

Figures from this run are in `reports/figures/`.

## 7. Results on the real data

**Not yet run.** After `make run` on the real file, paste `reports/results.md`
here and answer these questions from it:

1. Does the primary model's PR-AUC interval sit clearly above both rules and
   the logistic model?
2. How large is the gap to the post-hoc model? That is the leakage avoided.
3. Does removing history lower PR-AUC by more than the interval width? If not,
   the feature store is not justified.
4. At the client's false-alert cost, how many alerts per day does the chosen
   threshold raise, and can the review team handle that number?
5. Does the fraud rate differ sharply between train and test periods? If so,
   treat the test metrics as conditional on that shift.

## 8. Deployment

The model bundle holds the model, feature list, threshold and version. The
FastAPI service builds features with the same function used in training, and a
test checks that online and offline scores are identical. Before production:

- Serve account history from a feature store updated per transaction.
- Monitor score distribution, alert rate and precision of reviewed alerts.
- Re-fit on a schedule and after any drift alarm; re-choose the threshold each time.
- Keep a small random sample of unblocked transactions for unbiased labels.

## 9. Next steps, in order of expected value

1. Run on the real file and complete Section 7.
2. Obtain the real false-alert cost and review capacity.
3. Rolling-origin evaluation across several cut points.
4. Hyper-parameter search on validation, with the test period still held out.
5. Probability calibration check (reliability curve) and, if needed, isotonic
   calibration on validation.
6. Per-prediction explanations (SHAP) for the analysts who review alerts.

## References

- E. A. Lopez-Rojas, A. Elmir, S. Axelsson. "PaySim: A financial mobile money
  simulator for fraud detection." 28th European Modeling and Simulation
  Symposium (EMSS), 2016.
- Dataset: <https://www.kaggle.com/datasets/ealaxi/paysim1>
- G. Ke et al. "LightGBM: A highly efficient gradient boosting decision tree."
  NeurIPS, 2017.
- T. Saito, M. Rehmsmeier. "The precision-recall plot is more informative than
  the ROC plot when evaluating binary classifiers on imbalanced datasets."
  PLOS ONE, 2015.
