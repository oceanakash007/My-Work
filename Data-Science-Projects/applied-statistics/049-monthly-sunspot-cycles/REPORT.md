# Report · 049 Sunspots

| Method | MAE h=1 | h=3 | h=6 | h=11 | all h | Skill vs clim. |
|---|---|---|---|---|---|---|
| Climatology | 36.2 | 35.9 | 36.4 | 41.3 | 37.7 | 0% |
| Naive | 20.9 | 53.1 | 67.9 | 23.6 | 45.9 | −22% |
| Cycle naive (11 y earlier) | 23.6 | 23.3 | 22.1 | 23.6 | 23.1 | +39% |
| AR (AIC) | 12.0 | 18.8 | 20.5 | 24.8 | 20.3 | +46% |
| Harmonic + AR(2) | 13.2 | 24.0 | 27.1 | 30.9 | 26.0 | +31% |
| NNAR | 11.5 | 19.9 | 19.7 | 24.6 | 20.2 | +46% |
| Analog | 16.8 | 22.1 | 23.6 | 32.0 | 24.4 | +35% |
| Combination | 11.4 | 19.1 | 20.1 | 24.9 | 20.4 | +46% |

Combination vs cycle naive: +51% (h=1), +12% (h=5, n.s.), −6% (h=11, n.s.).
Caveat: superseded v1 series; fixed 11-year cycle benchmark.
