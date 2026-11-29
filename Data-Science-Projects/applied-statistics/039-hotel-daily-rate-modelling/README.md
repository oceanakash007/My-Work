# 039 · Predicting hotel room rates at booking time

15,402 bookings at a Lisbon resort hotel (Antonio et al. 2019; `modeldata`).
Train on arrivals before May 2017, test on May–Aug 2017. Historical-rate
baseline, ridge with seasonal splines, LightGBM; leakage and validation audits.

**Real data** (R `modeldata::hotel_rates` via Rdatasets). `make run` takes ~15 s.

## Main findings

- MAE (EUR): last year's rate 39.1, ridge 21.3, **LightGBM 18.6** (MAPE 13%).
- **A random split reports MAE 9.4** — half the honest time-based error.
- Post-booking fields (assigned room, changes) barely matter here (18.6 → 18.4).
- Top features: last year's rate, reserved room type, lead time, agent, meal plan.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p039/features.py` | Preparation, rare-level pooling from training counts, booking-time design |
| `src/p039/pipeline.py` | Time split, models, leakage and random-split comparisons, permutation importance, figure |
| `tests/` | Pooling and design alignment |
| `paper/` | Manuscript |
