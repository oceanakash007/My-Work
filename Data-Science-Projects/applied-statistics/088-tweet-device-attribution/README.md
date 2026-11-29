# 088 · Device is not author: Android vs iPhone attribution of a politician's tweets

The data are the `dslabs::trump_tweets` archive (20,761 tweets). The analysis uses original Android and iPhone tweets from the campaign launch (June 2015) to the last Android tweet (25 March 2017). It trains on June 2015–June 2016 and tests on July 2016–March 2017, using text n-grams (links removed), metadata (Eastern-time hour, links, hashtags, …) or both. The model is then applied to the 1,607 tweets posted after the account switched to iPhone only.

**Real data** (Rdatasets `dslabs/trump_tweets`). `make run` takes about 30 seconds.

## Main findings

- Links appear in 69% of iPhone tweets and 1% of Android tweets. 45% of Android tweets are posted 05:00–10:00 Eastern, against 8% of iPhone tweets.
- Temporal-test AUC: text + metadata 0.950, metadata only 0.944, text without links 0.898. Random CV in the training period gives the same picture (no optimism).
- After the switch, 59% of tweets (all iPhone) are flagged "Android-like", against 10% of iPhone tweets before. The style persisted while the device label changed, so device is only a proxy for author, and the label drifts.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p088/feats.py` | URL cleaning, local-time and surface metadata, bootstrap AUC |
| `src/p088/pipeline.py` | Filtering, descriptive contrasts, temporal vs random validation, quarterly AUC, post-switch drift |
| `tests/` | Feature extraction (time zones, flags), AUC bootstrap |
| `paper/` | Manuscript |
