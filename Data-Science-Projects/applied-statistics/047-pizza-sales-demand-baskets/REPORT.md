# Report · 047 Pizza demand and baskets

Demand (56 test days): GLM MAE 19.9 (MAPE 15.1%), 4-week weekday mean 24.2, 28-day mean 23.9, last week 25.7.
GLM − 4-week mean: −4.3 (−7.0 to −1.5). Poisson noise floor MAE ≈ 9.4. Overdispersion 2.74.

Baskets (496 pairs, 21,350 orders): Fisher nominal p<0.05: 114 (exp. 25); Fisher BH: 1; permutation BH: 0.
Max lift 1.50 (null max-lift p 0.77). Mean lift: observed 1.092 vs permutation null 1.099.
Interpretation: order-size variation inflates lift; the synthetic generator has no pizza preferences.
