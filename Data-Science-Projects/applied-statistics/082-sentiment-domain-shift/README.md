# 082 · Sentiment under domain shift: movie reviews → product-review sentences

2,000 movie reviews (source) and 3,630 annotated product-review sentences (target, 13 products).
Movie-trained TF-IDF logistic vs Hu–Liu opinion lexicon vs in-domain model; learning curves with 50–1,000
target labels alone or combined with source data.

**Real data** (NLTK `movie_reviews`, `product_reviews_1/2`, `opinion_lexicon`). `make run` ~35 seconds.

## Main findings

- In-domain movie accuracy 87.8%; on product sentences balanced accuracy 66.0% (AUC 0.716).
- Lexicon 65.4% (AUC 0.758); in-domain product model 76.7% (AUC 0.856).
- Target-only needs ~500 labels to match the movie model; combining helps at small budgets (100: 65.8 vs 58.5).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p082/data.py` | Sentence labels from feature annotations; lexicon scoring |
| `src/p082/pipeline.py` | Transfer, lexicon, in-domain, learning curves, figure |
| `tests/` | Lexicon scoring |
| `paper/` | Manuscript |
