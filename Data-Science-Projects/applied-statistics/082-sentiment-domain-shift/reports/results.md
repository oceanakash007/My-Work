### Sentiment of 1,815 held-out product-review sentences

| Model | Target labels | Accuracy (%) | Balanced accuracy (%) | AUC |
|---|---|---|---|---|
| Movie-trained logistic (threshold 0.5) | 0 | 63.3 | 66.0 | 0.716 |
| Movie-trained logistic (prior-matched threshold) | 0 | 67.5 | 64.9 | 0.716 |
| Opinion lexicon (Hu and Liu) | 0 | 72.7 | 65.4 | 0.758 |
| In-domain logistic (all pool labels) | 1,815 | 78.9 | 76.7 | 0.856 |

_Positive sentences are 64% of the target data; balanced accuracy averages accuracy on positive and negative sentences._

### Key quantities

| Quantity | Value |
|---|---|
| n_movie | 2,000 |
| n_sent | 3,630 |
| n_products | 13 |
| pct_pos_target | 64 |
| movie_len | 792 |
| sent_len | 20 |
| acc_movie_cv | 87.8 |
| pct_lex_ties | 27 |
| bal_t_50 | 53.9 |
| bal_c_50 | 63.8 |
| bal_t_100 | 58.5 |
| bal_c_100 | 65.8 |
| bal_t_250 | 62.5 |
| bal_c_250 | 66.6 |
| bal_t_500 | 66.3 |
| bal_c_500 | 68.1 |
| bal_t_1000 | 71.5 |
| bal_c_1000 | 72.7 |
| bal_src | 66.0 |
| auc_src | 0.716 |
| acc_src | 63.3 |
| bal_srcpm | 64.9 |
| auc_srcpm | 0.716 |
| acc_srcpm | 67.5 |
| bal_lex | 65.4 |
| auc_lex | 0.758 |
| acc_lex | 72.7 |
| bal_ind | 76.7 |
| auc_ind | 0.856 |
| acc_ind | 78.9 |
| n_pool | 1,815 |
| runtime_min | 0.5 |
