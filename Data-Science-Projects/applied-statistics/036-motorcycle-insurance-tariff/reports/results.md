### Multiplicative tariff: GLM relativities by rating factor (reference levels = 1)

| Factor | Level | Policy-years | Claims | Frequency relativity | Severity relativity | Pure premium relativity |
|---|---|---|---|---|---|---|
| Owner age | 0-17 | 464 | 10 | 4.23 | 0.43 | 1.82 |
| Owner age | 18-24 | 4,057 | 151 | 5.35 | 0.52 | 2.76 |
| Owner age | 25-34 | 10,154 | 240 | 2.77 | 0.85 | 2.35 |
| Owner age | 35-44 | 13,989 | 93 | 1.00 | 1.00 | 1.00 |
| Owner age | 45-54 | 25,240 | 141 | 0.81 | 0.53 | 0.43 |
| Owner age | 55-64 | 9,379 | 56 | 0.91 | 0.38 | 0.34 |
| Owner age | 65+ | 1,954 | 6 | 0.54 | 0.39 | 0.21 |
| Owner sex | K | 7,126 | 61 | 0.73 | 0.95 | 0.69 |
| Owner sex | M | 58,111 | 636 | 1.00 | 1.00 | 1.00 |
| Zone | 1 | 6,205 | 183 | 4.32 | 1.14 | 4.93 |
| Zone | 2 | 10,103 | 167 | 2.55 | 1.37 | 3.49 |
| Zone | 3 | 11,677 | 123 | 1.56 | 0.97 | 1.51 |
| Zone | 4 | 32,628 | 196 | 1.00 | 1.00 | 1.00 |
| Zone | 5 | 1,582 | 9 | 0.80 | 0.84 | 0.67 |
| Zone | 6 | 2,800 | 18 | 1.10 | 0.77 | 0.85 |
| Zone | 7 | 241 | 1 | 0.69 | 0.02 | 0.02 |
| MC class (EV ratio) | 1 | 5,190 | 46 | 1.36 | 0.64 | 0.87 |
| MC class (EV ratio) | 2 | 3,990 | 57 | 1.73 | 0.77 | 1.33 |
| MC class (EV ratio) | 3 | 21,666 | 166 | 1.00 | 1.00 | 1.00 |
| MC class (EV ratio) | 4 | 11,740 | 98 | 1.12 | 0.77 | 0.87 |
| MC class (EV ratio) | 5 | 13,440 | 149 | 1.68 | 0.86 | 1.45 |
| MC class (EV ratio) | 6 | 8,880 | 175 | 2.65 | 1.16 | 3.07 |
| MC class (EV ratio) | 7 | 331 | 6 | 1.64 | 1.22 | 1.99 |
| Vehicle age | 0-1 | 4,955 | 126 | 2.95 | 3.46 | 10.20 |
| Vehicle age | 15+ | 25,589 | 106 | 0.55 | 0.88 | 0.48 |
| Vehicle age | 2-4 | 9,754 | 145 | 1.67 | 3.22 | 5.37 |
| Vehicle age | 5-8 | 9,291 | 139 | 1.29 | 2.09 | 2.71 |
| Vehicle age | 9-14 | 15,648 | 181 | 1.00 | 1.00 | 1.00 |
| Bonus class | 1-2 | 19,893 | 207 | 0.83 | 1.00 | 0.83 |
| Bonus class | 3-4 | 9,616 | 121 | 0.99 | 1.05 | 1.04 |
| Bonus class | 5-7 | 35,728 | 369 | 1.00 | 1.00 | 1.00 |

_Frequency: Poisson GLM with log duration offset; severity: gamma GLM weighted by claim count; both on aggregated rating cells._

### Cross-validated frequency deviance: does a zone x class interaction help, and does credibility weighting matter?

| Model | Out-of-sample Poisson deviance (5 folds) | Difference vs main effects |
|---|---|---|
| Main effects | 3,470.8 | +0.0 |
| Main effects + raw zone x class ratios | 3,836.4 | +365.6 |
| Main effects + credibility zone x class | 3,472.2 | +1.5 |
| Null (overall frequency) | 4,306.5 | +835.8 |

_Raw ratios: observed/expected claims per zone x class cell in training data. Credibility: Buhlmann-Straub weights shrink the ratios towards the overall ratio._

### Key quantities

| Quantity | Value |
|---|---|
| n | 64,548 |
| duration | 65,237 |
| claims | 697 |
| freq_pm | 10.7 |
| sev | 24,450 |
| pct_zero_dur | 3.2 |
| n_cells | 4,932 |
| n_cells_claims | 509 |
| pct_cells_noclaim | 90 |
| zone1_pp | 4.93 |
| zone7_pp | 0.02 |
| class7_pp | 1.99 |
| class6_pp | 3.07 |
| class1_pp | 0.87 |
| age1824_f | 5.35 |
| age65_f | 0.54 |
| veh01_f | 2.95 |
| veh15_f | 0.55 |
| female_f | 0.73 |
| bonus12_f | 0.83 |
| sev_se_max | 1.23 |
| sev_n_sig | 10 |
| freq_n_sig | 14 |
| n_par | 25 |
| cv_raw_diff | +365.6 |
| cv_cred_diff | +1.5 |
| cv_null_diff | +835.8 |
| z_median | 0.00 |
| z_min | 0.00 |
| z_max | 0.53 |
| runtime_min | 0.0 |
