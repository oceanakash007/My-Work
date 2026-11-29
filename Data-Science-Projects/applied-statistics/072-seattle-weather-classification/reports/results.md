### Weather labels by year

| Year | sun | rain | fog | drizzle | snow |
|---|---|---|---|---|---|
| 2012 | 118 | 191 | 5 | 31 | 21 |
| 2013 | 173 | 158 | 16 | 15 | 3 |
| 2014 | 187 | 148 | 28 | 0 | 2 |
| 2015 | 162 | 144 | 52 | 7 | 0 |

_Labels are dataset annotations; fog and drizzle frequencies change sharply between years._

### Classification of daily weather labels

| Model | Accuracy, random 5-fold CV (%) | Accuracy, 2015 hold-out (%) | Balanced accuracy, 2015 (%) | Macro F1, 2015 |
|---|---|---|---|---|
| Rule (wet -> rain, cold wet -> snow, else sun) | 84.9 | 83.8 | 50.0 | 0.46 |
| Multinomial logistic | 84.9 | 83.6 | 49.8 | 0.37 |
| LightGBM | 84.7 | 82.2 | 50.3 | 0.39 |

_Random cross-validation mixes years; the 2015 hold-out trains on 2012-2014._

### Key quantities

| Quantity | Value |
|---|---|
| n_days | 1,461 |
| pct_sun | 43.8 |
| pct_rain | 43.9 |
| pct_fog | 6.9 |
| pct_drizzle | 3.6 |
| pct_snow | 1.8 |
| chi_labels | 99 |
| p_labels | 4.9e-19 |
| fog_2012 | 5 |
| drizzle_2012 | 31 |
| fog_2015 | 52 |
| drizzle_2015 | 7 |
| pct_dry_rain | 7 |
| fog_recall | 8 |
| fog_as_sun | 90 |
| cv_rule | 84.9 |
| ho_rule | 83.8 |
| bal_rule | 50.0 |
| cv_lr | 84.9 |
| ho_lr | 83.6 |
| bal_lr | 49.8 |
| cv_gbm | 84.7 |
| ho_gbm | 82.2 |
| bal_gbm | 50.3 |
| dry_majority_2015 | 73 |
| runtime_min | 0.1 |
