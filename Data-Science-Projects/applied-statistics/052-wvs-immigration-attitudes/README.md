# 052 · How much do immigration-policy attitudes differ between countries? (WVS waves 3–6)

184,924 respondents, 80 countries, 140 country-waves (1994–2009). Three-level method-of-moments variance
decomposition (country / wave-within-country / individual) with country bootstrap; within-country trends
pooled by DerSimonian–Laird meta-analysis.

**Real data** (R `stevedata::wvs_immig` via Rdatasets). `make run` ~30 seconds.

## Main findings

- National means range 1.70 (Burkina Faso) to 3.07 (Malaysia); 11%–90% restrictive …
- … yet countries explain only 8.2% (5.4–10.9) of variance; waves-within-country 3.1%; individuals 88.7%.
- Average change −0.05/decade (−0.13 to +0.02) but τ = 0.25, I² = 98%: 15 countries more restrictive, 24 more open.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p052/varcomp.py` | One-way and nested variance components; DerSimonian–Laird |
| `src/p052/pipeline.py` | Data audit, decomposition + bootstrap, trends, figure |
| `tests/` | Recovery of simulated ICCs and components; meta-analysis edge cases |
| `paper/` | Manuscript |
