### Tweet characteristics by device, 2015-06 to 2017-03

| Feature | Android | iPhone |
|---|---|---|
| Contains a link | 0.7 | 68.9 |
| Starts with @ (reply or quoted user) | 7.7 | 3.6 |
| Has a hashtag | 1.9 | 47.9 |
| Exclamation marks per tweet | 0.8 | 0.8 |
| Word in capitals (4+ letters) | 23.4 | 22.5 |
| Posted 05:00--09:59 Eastern (%) | 44.5 | 8.1 |

_Percent of tweets except for exclamation marks (mean count)._

### Discrimination (AUC) of Android versus iPhone tweets: random cross-validation within 2015--2016-07 versus training on that period and testing on 2016-07 to 2017-03

| Features | Random 5-fold CV (training period) | Later period (temporal test) | Temporal 95% CI |
|---|---|---|---|
| Metadata only | 0.923 | 0.944 | 0.934--0.954 |
| Text only (links removed) | 0.923 | 0.898 | 0.884--0.912 |
| Text + metadata | 0.949 | 0.950 | 0.940--0.959 |
| Text only (links kept) |  | 0.936 | 0.925--0.946 |

_Logistic regression on word (1-2) and character (2-4) n-grams and/or metadata (local time, link, leading @, hashtags, mentions, exclamation marks, capitals, length). Bootstrap CI resamples test tweets._

### Temporal test period by quarter

| Quarter | Tweets | AUC (text + metadata) | Android (%) |
|---|---|---|---|
| 2016Q3 | 766 | 0.942 | 42 |
| 2016Q4 | 651 | 0.978 | 36 |
| 2017Q1 | 436 | 0.902 | 62 |

### Key quantities

| Quantity | Value |
|---|---|
| n_raw | 20,761 |
| n_tr | 2,745 |
| n_te | 1,853 |
| n_post | 1,607 |
| andr_tr | 53 |
| andr_te | 44 |
| url_and | 1 |
| url_iph | 69 |
| at_and | 8 |
| at_iph | 4 |
| hash_and | 2 |
| hash_iph | 48 |
| morn_and | 45 |
| morn_iph | 8 |
| auc_meta | 0.944 |
| auc_meta_ci | 0.944 (95% CI 0.934 to 0.954) |
| cv_meta | 0.923 |
| auc_text | 0.898 |
| auc_text_ci | 0.898 (95% CI 0.884 to 0.912) |
| cv_text | 0.923 |
| auc_both | 0.950 |
| auc_both_ci | 0.950 (95% CI 0.940 to 0.959) |
| cv_both | 0.949 |
| auc_url | 0.936 |
| auc_url_ci | 0.936 (95% CI 0.925 to 0.946) |
| auc_q_min | 0.90 |
| auc_q_max | 0.98 |
| thr_tpr | 83 |
| fpr | 10 |
| post_flag | 59 |
| post_url | 25 |
| te_iph_url | 77 |
| te_and_url | 0 |
| runtime_min | 0.3 |
