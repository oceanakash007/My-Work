# 056 · Minneapolis police use of force, 2016–2021: trends around May 2020, force types, concentration

12,925 force actions → 5,310 incidents. Negative binomial interrupted time series with seasonality and
two level shifts (Jun–Aug 2020; from Sep 2020), annual force mix and recorded race, injuries by force type,
neighbourhood concentration.

**Real data** (R `openintro::mn_police_use_of_force` via Rdatasets). `make run` ~5 seconds.

## Main findings (a data-quality result)

- Pre-2020 decline (RR 0.91/yr). Jun–Aug 2020: about half the expected level (0.52).
- Sep 2020: 37 → 174 incidents in one month; level 2.64× thereafter — most likely a recording break, not behaviour.
- Chemical irritant 24% → 3% of actions; Taser 6% → 20%. Black subjects 61–67% every year.
- Ten neighbourhoods = 53% of incidents (Gini 0.65); rankings stable pre/post (ρ = 0.87).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p056/its.py` | Incident construction, segmented and two-break NB models, Gini |
| `src/p056/pipeline.py` | Monthly ITS, annual mix, concentration, injuries, figure |
| `tests/` | Incident collapsing, level-drop recovery, Gini bounds |
| `paper/` | Manuscript |
