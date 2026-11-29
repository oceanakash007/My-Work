# 057 · Gender and custody in Crown Court drug sentencing (England & Wales, 2012–2015)

16,973 drug cases. Nested logits (offence/drug/culpability → age/record → 37 guideline factors), AMEs,
heterogeneity by culpability/drug, complete-case check, Cinelli–Hazlett robustness values.

**Real data** (R `causaldata::ccdrug` via Rdatasets). `make run` ~1.5 minutes.

## Main findings

- Custody: men 56.8%, women 34.2% (raw gap +22.5 pp).
- Adjusted gap +13.2 pp (+11.1 to +15.3); 41% of raw gap explained by measured factors.
- Complete-case (recorded previous convictions): +8.3 pp.
- Robustness value 7.2% (to lose significance) vs culpability's 3.4% partial R² with custody.
- Data issue: 64% missing previous convictions; 3,566 "first offences" with prior convictions recorded.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p057/sensitivity.py` | Robustness value, partial R², AME |
| `src/p057/pipeline.py` | Nested models, bootstrap, sensitivity, heterogeneity, figure |
| `tests/` | Robustness values match Cinelli & Hazlett's published example |
| `paper/` | Manuscript |
