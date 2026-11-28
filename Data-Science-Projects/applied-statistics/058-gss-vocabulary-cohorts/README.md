# 058 · Age, period and cohort in GSS vocabulary scores, 1978–2016

27,408 WORDSUM scores, 20 surveys. Raw vs education-adjusted period trends, two-factor APC model
comparison (assumptions stated), cohort profiles at ages 30–49.

**Real data** (R `carData::GSSvocab` via Rdatasets). `make run` ~3 seconds.

## Main findings

- Education 12.5 → 13.7 years; vocabulary flat (5.86 → 6.00); raw trend +0.040/decade.
- Holding education constant: −0.118/decade (−0.137 to −0.098).
- Age + cohort fits best of the two-factor models (weakly); adjusted scores fall 6.71 → 5.48 from the 1925 to the 1985 cohort (ages 30–49).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p058/apc.py` | Cohort construction; check of the APC linear identity |
| `src/p058/pipeline.py` | Descriptives, trend models, two-factor APC comparison, cohort profiles, figure |
| `tests/` | Cohort arithmetic and exact linear dependence |
| `paper/` | Manuscript |
