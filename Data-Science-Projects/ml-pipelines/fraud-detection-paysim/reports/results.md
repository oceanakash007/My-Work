**Synthetic sample - these numbers only show the code runs. They are not findings about fraud.**

| Model | PR-AUC (95% CI) | ROC-AUC | Recall @ top 0.5% | Precision @ top 0.5% | Cost reduction | Alerts |
|---|---|---|---|---|---|---|
| Rule: isFlaggedFraud | 0.012 (0.005-0.022) | 0.503 | 0.7% | 0.7% | 87.2% | 59,819 |
| Rule: drains account | 0.026 (0.022-0.029) | 0.841 | 2.1% | 2.0% | 87.2% | 59,819 |
| Logistic (pre-auth) | 0.506 (0.445-0.557) | 0.989 | 49.0% | 47.8% | 96.4% | 7,472 |
| LightGBM (pre-auth) | 0.748 (0.706-0.782) | 0.996 | 71.2% | 69.6% | 99.1% | 2,724 |
| LightGBM (pre-auth, no history) | 0.665 (0.612-0.718) | 0.996 | 67.5% | 65.9% | 99.1% | 3,983 |
| LightGBM (post-hoc, leaky for blocking) | 0.879 (0.847-0.910) | 0.998 | 79.8% | 77.9% | 99.3% | 1,893 |

Test period: steps 596-744, 59,819 rows, 292 frauds (0.488%). Cost = missed fraud amount + 500.0 per false alert, threshold chosen on validation. Cost reduction is relative to having no detection at all; Alerts is the number raised at that threshold.

Sensitivity of the primary model to the assumed false-alert cost:

| False-alert cost | Threshold | Alerts | Precision | Recall | Cost reduction |
|---|---|---|---|---|---|
| 50 | 0.0004 | 5,561 | 5.3% | 100.0% | 99.9% |
| 500 | 0.0051 | 2,724 | 10.5% | 97.9% | 99.1% |
| 5,000 | 0.0215 | 1,317 | 20.8% | 93.8% | 97.1% |
