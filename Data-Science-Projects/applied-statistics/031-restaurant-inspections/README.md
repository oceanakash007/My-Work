# 031 · Restaurant inspections: do scores improve after a poor year, beyond regression to the mean?

27,178 Anchorage health inspections (1,618 business names, 2000–2019). Data
audit, variance components, weekend effect with fixed effects, and a
reliability-based regression-to-the-mean benchmark.

**Real data** (R `causaldata::restaurant_inspections` via Rdatasets). `make run` takes ~30 s.

## Main findings

- **Audit:** "NumberofLocations" correlates 0.97 with inspection records per
  name (McDonald's = 646); it is not a location count, so it was not used.
- Single-inspection reliability 0.49 (between SD 4.3, within SD 4.4 points).
- After a poor year (< 90): +5.5 points; regression to the mean predicts +1.5;
  excess +4.0 (3.6–4.4), or +2.9 (2.5–3.3) beyond the benchmark's bias in other years.
- Weekend inspections: −0.08 points with business and year FE (no effect).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p031/rtm.py` | Unbalanced variance components, business-year pairs, regression-to-the-mean prediction |
| `src/p031/pipeline.py` | Audit, distribution, FE weekend model, RTM comparison with cluster bootstrap, figures |
| `tests/` | Variance recovery; RTM benchmark is unbiased under no true change |
| `paper/` | Manuscript |
