# 087 · Have inaugural addresses become simpler?

The data are all 60 US inaugural addresses in NLTK, 1789–2025. Measures are words per sentence and per clause, Flesch–Kincaid grade, the share of words with 3+ syllables, MATTR-500 and the rate of we/us/our. Syllable counts are validated against CMUdict. Timing is tested with a continuous broken-line fit and a profile-likelihood set.

**Real data** (NLTK `inaugural`, `cmudict`). `make run` takes a few seconds.

## Main findings

- Words per sentence: 43 (1789–1849) → 19 (2000–2025), ρ = −0.88. Words per clause: 33 → 16, so the decline is not just punctuation.
- Flesch–Kincaid grade: 20 → 9. Address length shows no trend. Lexical diversity (MATTR) declines only weakly.
- We/us/our per 1,000 words: 18 → 63. The rise starts after about 1865 (set 1828–1903).
- The timing of syntactic simplification is not sharply identified: the break for sentence length is 1937, with a set spanning 1820–1972. The decline was gradual and has been flat since about 1950.
- The syllable heuristic matches CMUdict for 95.6% of tokens, and FK correlates 1.000 between the two methods.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p087/readability.py` | Sentence and clause splitter, syllables, FK, MATTR, broken-line change point |
| `src/p087/pipeline.py` | Measures, CMUdict validation, era table, trends, figure |
| `tests/` | Splitter, syllables, FK, MATTR, hinge recovery |
| `paper/` | Manuscript |
