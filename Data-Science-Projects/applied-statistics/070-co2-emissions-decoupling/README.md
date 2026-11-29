# 070 · Growth without emissions? Kaya–LMDI decomposition and absolute decoupling, 1990–2022

World CO2 change decomposed (LMDI-I) into population, affluence, energy intensity, carbon intensity;
decoupling census for 117 countries (2005–2022) on territorial and consumption bases.

**Real data** (Our World in Data `owid/co2-data` on GitHub). `make run` ~3 seconds.

## Main findings

- World CO2 22.8 → 37.5 Gt: affluence +20.6, population +12.1, energy intensity −15.9, carbon intensity −2.1 Gt.
- 36 countries decoupled territorially, 30 on consumption, 29 both; ≈28% of 2022 emissions.
- US, Japan, Germany, Canada decoupled; China, India, Indonesia did not (relative decoupling only).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p070/lmdi.py` | Kaya factors and additive LMDI-I |
| `src/p070/pipeline.py` | World decomposition, country census, figure |
| `tests/` | Exact additivity of LMDI |
| `paper/` | Manuscript |
