# 078 · Winners and losers among wintering birds: Ontario Christmas Bird Count, 1970–2017

108 species; per-species NB trends with log-effort offset, BH-FDR, empirical-Bayes shrinkage; effort sensitivity.

**Real data** (R `bayesrules::bird_counts`, Bird Studies Canada via TidyTuesday). `make run` ~3 seconds.

## Main findings

- 56 species increased, 25 decreased (FDR 5%); median +19% per decade.
- Declines: Evening Grosbeak (−77%/decade), Ruffed Grouse, Ring-necked Pheasant, Pine Grosbeak, Starling.
- Increases: Trumpeter Swan (+752%), scoters, Ruddy Duck, Wild Turkey, Red-bellied Woodpecker.
- Effort stable after 1970; trends unchanged with effort as covariate (ρ = 0.99).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p078/trend.py` | NB trend with offset, EB shrinkage, BH |
| `src/p078/pipeline.py` | Species loop, sensitivity, tables, figure |
| `tests/` | Trend recovery; differential shrinkage |
| `paper/` | Manuscript |
