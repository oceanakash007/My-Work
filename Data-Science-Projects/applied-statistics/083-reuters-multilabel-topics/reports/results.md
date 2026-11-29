### One-vs-rest linear SVM on Reuters-21578 ModApte (90 categories, 3,019 test documents)

| Decision rule | Micro-F1 | Macro-F1 | Documents with no label (%) |
|---|---|---|---|
| Default threshold (0) | 0.855 | 0.378 | 9.7 |
| Per-label tuned thresholds | 0.835 | 0.536 | 1.5 |
| Tuned + at least one label | 0.838 | 0.540 | 0.0 |

_Per-label thresholds chosen to maximise F1 in 3-fold cross-validation on the training set._

### Per-label F1 by label frequency

| Training documents per label | Labels | Mean F1 (default) | Mean F1 (tuned) |
|---|---|---|---|
| 1-9 | 30 | 0.030 | 0.226 |
| 10-49 | 34 | 0.401 | 0.605 |
| 50-199 | 18 | 0.697 | 0.773 |
| 200+ | 8 | 0.865 | 0.869 |

### Key quantities

| Quantity | Value |
|---|---|
| n_train | 7,769 |
| n_test | 3,019 |
| n_labels | 90 |
| cardinality | 1.23 |
| top10_share | 75 |
| n_rare | 30 |
| micro_def | 0.855 |
| macro_def | 0.378 |
| empty_def | 9.7 |
| micro_tuned | 0.835 |
| macro_tuned | 0.536 |
| empty_tuned | 1.5 |
| micro_one | 0.838 |
| macro_one | 0.540 |
| empty_one | 0.0 |
| rho_freq_f1 | 0.83 |
| f1_rare_def | 0.03 |
| f1_rare_tun | 0.23 |
| f1_common | 0.87 |
| n_zero_f1 | 37 |
| runtime_min | 0.3 |
