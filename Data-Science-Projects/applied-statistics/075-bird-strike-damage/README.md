# 075 · When do bird strikes disrupt flights? US wildlife strike reports, 1990–1999

19,302 airline strike reports; outcome = any effect on flight (10.2%). Logistic risk factors (phase, bird size
from species, flock size, aircraft mass, height, speed); temporal hold-out prediction vs LightGBM.

**Real data** (R `openintro::birds`, FAA extract). `make run` ~3 seconds.

## Main findings

- Disruption: 25% of take-off-run strikes vs 3% on approach (OR 25.0).
- Large birds OR 4.56, medium 1.82; 11–100 birds OR 6.78.
- 1997–99 hold-out: AUC 0.847 (logistic) vs 0.856 (LightGBM); top decile captures 40% of disruptions.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p075/prep.py` | Outcome, bird-size and flock-size derivation |
| `src/p075/pipeline.py` | Logistic model, temporal prediction, figure |
| `tests/` | Bird-size classification |
| `paper/` | Manuscript |
