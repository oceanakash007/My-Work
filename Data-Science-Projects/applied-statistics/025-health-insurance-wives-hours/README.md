# 025 · Spousal health insurance and wives' working hours

22,272 married women, 1993 CPS (Olson 1998). Does being covered by the
husband's employer insurance reduce wives' hours? OLS, Tobit, margins, and
2SLS with the husband's own-job coverage as instrument.

**Real data** (R `Ecdat::HI` via Rdatasets). `make run` takes about 3 minutes (Tobit bootstrap).

## Main findings

- Raw gap −5.1 h/week; OLS −4.9; Tobit average effect −5.1.
- Margins: −7.9 pp probability of working; −2.9 h among workers.
- **2SLS: −1.7 h** (−2.3 to −1.0); exogeneity rejected (p ≈ 1e−53). Most of the
  OLS association is reverse causation: full-time working wives take their own coverage.
- Largest association for wives without children (−6.0 h).
- Exclusion restriction (husband's job coverage affects wife only via her coverage) is debatable; discussed in the paper.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p025/models.py` | Preparation, controls, Tobit MLE with Hessian SEs, Tobit average effects |
| `src/p025/pipeline.py` | OLS/WLS/Tobit/2SLS/control function, margins, heterogeneity, figures |
| `tests/` | Tobit parameter and average-effect recovery |
| `paper/` | Manuscript |
