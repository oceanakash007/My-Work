# 086 · The emoticon is the label: leakage in a distant-supervision tweet sentiment corpus

The corpus is NLTK `twitter_samples`: 5,000 positive and 5,000 negative tweets. Emoticons are audited first. Logistic regression on word and character n-grams is then trained with emoticons kept, with emoticons removed, and with emoticons and all punctuation removed. Cross-validation is grouped over duplicate texts. As an external check, the models are applied to 10,662 movie-review sentences (NLTK `sentence_polarity`) and compared with the Hu–Liu opinion lexicon.

**Real data** (NLTK). `make run` takes under a minute.

## Main findings

- 99.2% of positive tweets contain a positive emoticon and 99.1% of negative tweets a negative one. A two-line emoticon rule is 100% accurate on the 98.2% of tweets it covers.
- With emoticons kept, CV accuracy is 99.8%, and all 30 of the top features are emoticon fragments.
- With emoticons removed, accuracy is 77.6%; with punctuation also removed, 77.4%.
- Transfer to movie-review sentences is 57–58%. That is below the untrained lexicon (63.8%) and far below an in-domain model (78.9%).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p086/emo.py` | Emoticon regexes, stripping, rule classifier, Wilson interval |
| `src/p086/pipeline.py` | Audit, grouped CV, transfer, lexicon, feature inspection, figure |
| `tests/` | Emoticon detection edge cases (times, ratios, URLs), stripping, rule, Wilson interval |
| `paper/` | Manuscript |
