### Emoticons in the two label classes

| Label | Tweets | Positive emoticon (%) | Negative emoticon (%) | No emoticon detected (%) | Empty after stripping (%) |
|---|---|---|---|---|---|
| Positive | 5,000 | 99.2 | 0.6 | 0.8 | 0.0 |
| Negative | 5,000 | 1.5 | 99.1 | 0.9 | 0.0 |

### Accuracy of word and character n-gram logistic regression under different training and test conditions

| Evaluation | Training text | Test text | n | Accuracy (%) | 95% CI |
|---|---|---|---|---|---|
| Tweets, 5-fold CV | Full | Full | 10,000 | 99.8 | 99.7--99.9 |
| Tweets, 5-fold CV | Emoticons removed | Emoticons removed | 10,000 | 77.6 | 76.8--78.5 |
| Tweets, 5-fold CV | Emoticons and punctuation removed | Emoticons and punctuation removed | 10,000 | 77.4 | 76.5--78.2 |
| Tweets, 5-fold CV | Full | Emoticons removed | 10,000 | 75.1 | 74.3--76.0 |
| Movie-review sentences | Full tweets | Sentences | 10,662 | 57.9 | 57.0--58.8 |
| Movie-review sentences | Tweets, emoticons removed | Sentences | 10,662 | 57.3 | 56.3--58.2 |
| Movie-review sentences | Tweets, emoticons and punctuation removed | Sentences, punctuation removed | 10,662 | 57.4 | 56.4--58.3 |
| Movie-review sentences | Sentences (5-fold CV) | Sentences | 10,662 | 78.9 | 78.2--79.7 |
| Movie-review sentences | Opinion lexicon (no training) | Sentences | 10,662 | 63.8 | 62.9--64.8 |

_CV folds group identical emoticon-stripped texts. Lexicon ties on sentences are broken at random._

### Key quantities

| Quantity | Value |
|---|---|
| n_tweets | 10,000 |
| pos_pe | 99.2 |
| neg_ne | 99.1 |
| pos_none | 0.8 |
| neg_none | 0.9 |
| rule_cov | 98.2 |
| rule_acc | 100.0 |
| follow_pos | 7.8 |
| follow_neg | 3.5 |
| n_dup | 527 |
| cv_np | 77.4 |
| cv_np_ci | 77.4 (95% CI 76.5 to 78.2) |
| cv_full | 99.8 |
| cv_full_ci | 99.8 (95% CI 99.7 to 99.9) |
| cv_strip | 77.6 |
| cv_strip_ci | 77.6 (95% CI 76.8 to 78.5) |
| cv_cross | 75.1 |
| cv_cross_ci | 75.1 (95% CI 74.3 to 76.0) |
| lex_cov | 45.5 |
| lex_acc_cov | 74.5 |
| n_sent | 10,662 |
| tr_full | 57.9 |
| tr_full_ci | 57.9 (95% CI 57.0 to 58.8) |
| tr_strip | 57.3 |
| tr_strip_ci | 57.3 (95% CI 56.3 to 58.2) |
| tr_np | 57.4 |
| tr_np_ci | 57.4 (95% CI 56.4 to 58.3) |
| tr_in | 78.9 |
| tr_in_ci | 78.9 (95% CI 78.2 to 79.7) |
| tr_lex | 63.8 |
| tr_lex_ci | 63.8 (95% CI 62.9 to 64.8) |
| top_emo | 30 |
| n_top_all | 30 |
| top_emo_strip | 4 |
| runtime_min | 0.8 |
