# "Customers also bought": product recommendations from purchase histories

**Technical report, version 1.0**

## Summary

This project recommends products from what a customer has already bought, and
measures whether that beats simply showing best sellers.

- **What is established:** the full pipeline (loading, cleaning, split, four
  model types, evaluation, API) runs end to end and passes 12 tests, including
  hand-checked metric values and a check that already-bought items are never
  recommended.
- **What is not yet established:** any ranking quality on the real Amazon
  data. The code has only been run on a synthetic sample. Section 6 shows that
  run as proof the code works; Section 7 is where the real results go.
- **Main limitation to tell a client:** offline metrics measure how well the
  model predicts what people bought anyway. Whether recommendations cause
  extra sales can only be measured with an online A/B test.

## 1. Problem

An online shop wants a "customers also bought" panel and a personalised list.
Input: who bought what, and when. Output: for a product or a customer, the 10
products most likely to be bought next.

Three properties shape the design:

1. **Scale and sparsity.** Tens of millions of interactions, but each customer
   touches a tiny part of the catalogue.
2. **Popularity dominates.** A few products take most sales, so best-seller
   lists are a strong baseline and easy to mistake for a good model.
3. **The catalogue moves.** New products appear constantly. A model trained on
   the past cannot recommend what it has never seen.

## 2. Data

**Source.** Amazon Reviews 2023 (McAuley Lab): 571.54 million reviews from
54.51 million users on 48.19 million items, in 33 categories, with timestamps
in milliseconds. One category is processed at a time.

| Field used | Meaning |
|---|---|
| `user_id` | Reviewer |
| `parent_asin` | Product, with colour and size variants merged |
| `rating` | 1 to 5 stars |
| `timestamp` | Time of the review |

**Interpretation.** A review is treated as evidence of a purchase. Ratings are
not used by default, because the task is "what is bought together", not "what
is liked".

**Cleaning.**

1. Drop rows with missing ids.
2. Keep the earliest row per user-item pair.
3. Apply a 5-core: repeatedly remove users and items with fewer than 5
   interactions until none remain.

**Bias to keep in mind.** Reviews are a self-selected subset of purchases, and
the 5-core removes light users and rare products. Results describe engaged
reviewers, not all shoppers.

## 3. Method

### 3.1 Split

One global timeline: train on the earliest 80% of interactions, validate on
the next 10%, test on the last 10%. The dataset's official cutoffs can be used
instead through the config.

Leave-one-out (hold out each user's last item) is common in the literature and
is avoided here. It lets the model train on interactions that occur after
other users' test items, which leaks future popularity into training.

### 3.2 Who and what is scored

- A user is scored if they have at least one interaction before the cutoff and
  at least one after it. Users who first appear after the cutoff are excluded,
  and their share is reported.
- Items already in a user's history are removed from their recommendations.
- If a user's later purchase is an item that did not exist before the cutoff,
  it still counts as a target. Every model misses it. Their share is reported,
  along with the best recall that was achievable.

### 3.3 Models

| Model | Idea | Why included |
|---|---|---|
| Popularity (all time) | Best sellers | Floor |
| Popularity (recent) | Best sellers of the last 90 days | Stronger floor when tastes move |
| Item-kNN | Similarity = co-purchases / (sqrt(n_i x n_j) + shrink) | The literal "also bought" table; explainable |
| EASE (Steck, 2019) | Linear item-to-item weights with a closed-form solution | Strong, simple, one setting |
| SVD (Cremonesi et al., 2010) | Low-rank factorisation of the purchase matrix | Classic latent-factor reference |

No deep models are included. On data of this kind, well-tuned linear and
neighbourhood models are a demanding reference, and they must be beaten before
more complex models are justified.

### 3.4 Tuning and selection

Each model has a small grid (see `config.yaml`). Fit on train, score on
validation, keep the best setting by NDCG@10. The model with the best
validation score is the "selected" model. All models are then refit on
train plus validation and scored once on test.

### 3.5 Metrics

- **NDCG@10** (headline): rewards putting bought items near the top of 10.
- **Recall@10, Recall@50, Hit rate@10.**
- **Coverage@10:** share of the catalogue that appears in at least one user's
  top 10.
- **Uncertainty:** 95% bootstrap intervals over users; paired bootstrap for
  the lift of the selected model over the best baseline and over the
  runner-up model.

## 4. Reproducibility

One command (`make run`), one config file, fixed seed 42. The results table
and the tuning log are generated by code. The configuration used is copied
next to the outputs. Twelve automated tests cover: both input file types;
de-duplication and k-core; cutoffs; handling of new users and new items;
metric values against hand calculation; item-kNN and EASE against hand and
closed-form results; a sanity check that learned models beat popularity on
structured data; bootstrap helpers; the API including its fallback.

## 5. Threats to validity

| Threat | Status |
|---|---|
| Training on the future | Addressed: global time split |
| Tuning on test | Addressed: settings and model chosen on validation |
| Hiding the cold-start problem | Addressed: new-item purchases stay in the denominator and are reported |
| Offline is not online | Open: metrics reward predicting purchases that would have happened anyway. Needs an A/B test |
| Popularity bias in evaluation | Open: held-out purchases are themselves skewed to popular items, which favours popularity-leaning models |
| Reviews are not purchases | Open: reviewers are a self-selected subset |
| 5-core filter | Open: results exclude light users and rare items, where recommendation is hardest |
| One test window | Open: intervals reflect which users were sampled, not variation across time periods |
| Small grids | Open: if the best setting is at the edge of a grid, widen the grid |
| EASE restricted to popular items | Open: on large catalogues it cannot recommend the long tail |

## 6. Code validation run (synthetic sample, not findings)

To prove the code runs without the real file, a generator produces 227,420
interactions in the dataset's rating-file layout; 182,049 remain after
cleaning and the 5-core (16,783 users, 2,996 items). **Its purchase patterns
were invented by the author of this code, so ranking quality on it shows
nothing about real shoppers.** Runtime about 15 seconds on 2 CPU cores.

| Model | NDCG@10 (95% CI) | Recall@10 | Hit@10 | Recall@50 | Coverage@10 | Chosen settings |
|---|---|---|---|---|---|---|
| Item-kNN | 0.1520 (0.1460-0.1578) | 0.2241 | 0.3494 | 0.4719 | 25.4% | neighbors=200, shrink=100 |
| EASE | 0.1505 (0.1447-0.1562) | 0.2219 | 0.3468 | 0.4537 | 33.8% | max_items=10000, l2=200 |
| SVD | 0.1426 (0.1370-0.1481) | 0.2137 | 0.3359 | 0.4525 | 19.9% | rank=32 |
| Popularity (recent) | 0.0380 (0.0348-0.0414) | 0.0601 | 0.1116 | 0.1559 | 0.6% | none |
| Popularity (all time) | 0.0365 (0.0334-0.0397) | 0.0598 | 0.1121 | 0.1553 | 0.6% | none |

Test period from 2021-12-15: 6,987 users scored. 23.0% of test interactions
came from users with no history and were not scored.

What this run does confirm about the code:

- Every stage executes, and model selection used validation only: item-kNN
  was chosen there and also ranks first on test.
- The report separates real differences from noise. Item-kNN beats the best
  baseline by +299.4% (95% CI +265.3% to +338.0%), but its lead over EASE is
  +0.9% (95% CI -0.1% to +2.2%), which is not distinguishable from zero.
  EASE covers more of the catalogue (33.8% against 25.4%).
- Two chosen settings sit at the edge of their grids (item-kNN at the largest
  values, SVD at the smallest rank), so the grids are too narrow for this
  sample. The report flags this instead of presenting them as optimal.

What this run does **not** exercise: the sample contains no test purchases of
new items (0.0%), so the cold-start accounting is covered by a unit test only.

Figures from this run are in `reports/figures/`.

## 7. Results on the real data

**Not yet run.** After `make run` on a real category, paste
`reports/results.md` here and answer these questions from it:

1. Does the selected model beat the better popularity baseline, with the whole
   interval above zero? On real shopping data this margin is usually far
   smaller than on the sample.
2. Is the lead over the runner-up distinguishable from zero? If not, choose
   between them on coverage, explainability and serving cost.
3. What share of test purchases are new items, and what is the recall ceiling?
   A high share means a content-based model for new items is the priority.
4. What share of test interactions come from users with no history? These
   users only ever get the popularity fallback.
5. Does recall rise with history length (`recall_by_history.png`)? If
   short-history users are poorly served, session-based methods are next.
6. Are any chosen settings at the edge of their grid? If so, widen and rerun.

## 8. Deployment

The selected model is refit on all data and reduced to a table of the 50 most
similar items per item. Serving is a lookup and a sum, so response time does
not depend on the number of users.

- `/similar/{item}`: the "customers also bought" panel.
- `/recommend`: recommendations for a basket or a purchase history.
- Unknown items return best sellers, and the response says so.

For EASE and SVD the table keeps only each item's top 50 weights, so basket
recommendations from the API approximate the full model's scores. For item-kNN
they are exact up to the stored neighbour count.

Before production: rebuild the table on a schedule, monitor click-through and
the fallback rate, and run an A/B test against the current panel.

## 9. Next steps, in order of expected value

1. Run on a real category and complete Section 7.
2. Online A/B test of the selected model against best sellers.
3. Content-based model from product titles for new items.
4. Wider grids and a second test window.
5. Sequence-aware models for short-history users, compared against these
   baselines on the same split.

## References

- Y. Hou, J. Li, Z. He, A. Yan, X. Chen, J. McAuley. "Bridging Language and
  Items for Retrieval and Recommendation." arXiv:2403.03952, 2024.
- Dataset: <https://amazon-reviews-2023.github.io/>
- H. Steck. "Embarrassingly Shallow Autoencoders for Sparse Data." The Web
  Conference, 2019.
- P. Cremonesi, Y. Koren, R. Turrin. "Performance of recommender algorithms on
  top-N recommendation tasks." ACM RecSys, 2010.
- B. Sarwar, G. Karypis, J. Konstan, J. Riedl. "Item-based collaborative
  filtering recommendation algorithms." WWW, 2001.
