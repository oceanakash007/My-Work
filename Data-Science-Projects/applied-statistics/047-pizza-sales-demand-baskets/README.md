# 047 · Pizza sales: demand forecasting and an association-rule audit (synthetic data)

`gt::pizzaplace` (documented as **synthetic**): 49,574 pizzas, 21,350 orders, 2015.
Daily demand: Poisson GLM vs seasonal baselines (56 one-day-ahead forecasts).
Baskets: lift + Fisher tests for all 496 pizza pairs vs a size-preserving permutation null (1,000 shuffles), BH-FDR.

`make run` takes ~15 seconds.

## Main findings (associations that vanish)

- Demand is structured: Friday +24% vs Monday, month effects; GLM MAE 19.9 vs 24.2 for 4-week weekday mean.
- 114 pairs with Fisher p<0.05 (25 expected), 13 frequent pairs with lift>1.1 …
- … but **0 pairs** significant under the permutation null; null mean lift 1.099 ≈ observed 1.092.
- Apparent associations are order-size confounding; pizzas appear independently assigned by the generator.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p047/baskets.py` | Incidence matrix, pair table (support/confidence/lift/Fisher), permutation null, BH |
| `src/p047/pipeline.py` | Demand models and forecasts, basket audit, figures |
| `tests/` | Incidence/lift arithmetic, planted-rule detection, BH |
| `paper/` | Manuscript |
