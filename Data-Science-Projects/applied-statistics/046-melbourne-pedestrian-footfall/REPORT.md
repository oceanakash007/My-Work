# Report · 046 Melbourne footfall

| Method | MAE | MASE | MASE ordinary | MASE holiday-affected |
|---|---|---|---|---|
| Same hour last week | 145 | 1.079 | 0.905 | 3.498 |
| Mean of last 4 weeks | 129 | 0.962 | **0.815** | 3.010 |
| LightGBM (no holiday features) | 125 | 0.914 | 0.837 | 1.971 |
| LightGBM (with holidays) | **122** | **0.881** | 0.826 | **1.644** |

By sensor (LightGBM+hol vs 4-week mean): Birrarung 0.563/0.587, Bourke 1.270/1.246, QV 0.880/0.900, Southern Cross 0.743/1.037.
Only 12 holiday-affected test days — wide CIs.
