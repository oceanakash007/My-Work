# 008 · Does the choice of count model matter? Physician visits in the RAND HIE

20,186 person-years (7,160 reconstructed persons) from the RAND Health
Insurance Experiment. Six models for annual physician visits — Poisson,
negative binomial, zero-inflated Poisson and NB, hurdle NB, and a two-class
latent-class NB — compared by AIC/BIC, Vuong tests, observed vs expected
frequencies and a **person-grouped cross-validated log score**. Then: does
the model change the answer to "how much does 95% coinsurance cut visits?"

**Real data** (R `Ecdat` package via Rdatasets). Every number is produced by `make run`.

## Main findings

- Visits: mean 2.86, variance 20.3, 31% zeros. Poisson predicts 2,162 zeros
  against 6,308 observed.
- Best by BIC **and** out-of-sample log score: latent-class NB2 (48% low-use
  class), then hurdle NB2. Gains over NB2: +0.025 and +0.023 nats/observation.
- **The policy answer barely moves:** 95% coinsurance vs free care changes
  predicted visits by −16% to −23% across all six models, with overlapping CIs.

## Run it

```bash
make install && make run && make test && make paper     # run takes about 18 minutes (latent-class refits)
```

## Layout

| Path | Content |
|---|---|
| `src/p008/models.py` | Six model wrappers with a common interface (log-pmf, mean, pmf matrix); own latent-class NB2; Vuong test |
| `src/p008/pipeline.py` | Person reconstruction, fit, grouped CV, frequencies, policy predictions, bootstrap |
| `tests/` | Parameter recovery, pmf sums and means, latent classes, person reconstruction |
| `paper/` | Manuscript |
