### Factors associated with flight disruption after a strike (n = 12,161)

| Factor | Odds ratio | 95% CI | p |
|---|---|---|---|
| Phase: Climb | 8.73 | 7.11-10.72 | 0.000 |
| Phase: Descent | 1.52 | 0.94-2.46 | 0.088 |
| Phase: En Route | 5.64 | 4.02-7.90 | 0.000 |
| Phase: Landing Roll | 1.49 | 0.96-2.32 | 0.074 |
| Phase: Take-off run | 24.97 | 17.50-35.65 | 0.000 |
| Phase: Taxi | 2.28 | 0.50-10.43 | 0.287 |
| Bird size: large | 4.56 | 3.72-5.59 | 0.000 |
| Bird size: medium | 1.82 | 1.57-2.10 | 0.000 |
| Birds struck: 11-100 | 6.78 | 4.47-10.28 | 0.000 |
| Birds struck: 2-10 | 1.65 | 1.42-1.92 | 0.000 |
| Birds struck: Over 100 | 10.40 | 2.72-39.77 | 0.001 |
| Aircraft mass class: 1 | 2.56 | 1.96-3.34 | 0.000 |
| Aircraft mass class: 2 | 2.31 | 1.87-2.86 | 0.000 |
| Aircraft mass class: 3 | 2.06 | 1.71-2.48 | 0.000 |
| Aircraft mass class: 5 | 2.68 | 1.53-4.68 | 0.001 |
| log(1 + height, ft) | 1.16 | 1.09-1.23 | 0.000 |
| Speed (per 100 kt) | 0.44 | 0.34-0.57 | 0.000 |

_Logistic regression with all factors and time of day. References: approach phase, small/other birds, one bird struck, mass class 4 (largest common class)._

### Key quantities

| Quantity | Value |
|---|---|
| n | 19,302 |
| pct_disrupted | 10.2 |
| n_precautionary | 965 |
| n_aborted | 544 |
| n_other | 348 |
| n_engine | 116 |
| n_model | 12,161 |
| or_large | 4.56 |
| orci_large | 3.72-5.59 |
| or_medium | 1.82 |
| orci_medium | 1.57-2.10 |
| or_takeoff | 24.97 |
| orci_takeoff | 17.50-35.65 |
| or_flock | 6.78 |
| orci_flock | 4.47-10.28 |
| or_flocktwo | 1.65 |
| orci_flocktwo | 1.42-1.92 |
| or_climb | 8.73 |
| orci_climb | 7.11-10.72 |
| rate_takeoff | 25 |
| rate_approach | 3 |
| n_test | 2,014 |
| auc_lr | 0.847 |
| auc_gbm | 0.856 |
| bss_lr | 21.2 |
| bss_gbm | 23.1 |
| capture_top10 | 40 |
| runtime_min | 0.0 |
