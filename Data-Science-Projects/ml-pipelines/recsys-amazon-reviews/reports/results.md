**Synthetic sample - these numbers only show the code runs. They are not findings about real shoppers.**

| Model | NDCG@10 (95% CI) | Recall@10 | Hit@10 | Recall@50 | Coverage@10 | Chosen settings |
|---|---|---|---|---|---|---|
| Item-kNN | 0.1520 (0.1460-0.1578) | 0.2241 | 0.3494 | 0.4719 | 25.4% | neighbors=200, shrink=100 |
| EASE | 0.1505 (0.1447-0.1562) | 0.2219 | 0.3468 | 0.4537 | 33.8% | max_items=10000, l2=200 |
| SVD | 0.1426 (0.1370-0.1481) | 0.2137 | 0.3359 | 0.4525 | 19.9% | rank=32 |
| Popularity (recent) | 0.0380 (0.0348-0.0414) | 0.0601 | 0.1116 | 0.1559 | 0.6% | none |
| Popularity (all time) | 0.0365 (0.0334-0.0397) | 0.0598 | 0.1121 | 0.1553 | 0.6% | none |

Test period from 2021-12-15: 6,987 users scored, catalogue of 2,996 items. 23.0% of test interactions come from users with no history (not scored). 0.0% of the scored users' test interactions are on items new to the catalogue, which no model here can recommend; the best possible mean recall is 1.000.

Selected on validation: Item-kNN. Against the best baseline (Popularity (recent)), NDCG@10 lift on test is +299.4% (95% CI +265.3% to +338.0%, paired bootstrap over users). Against the runner-up model (EASE) the lift is +0.9% (95% CI -0.1% to +2.2%).
