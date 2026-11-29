# 084 · How short can a passage be? Authorship attribution on Project Gutenberg

The corpus is the NLTK Gutenberg selection: 18 books by 12 authors, about 2.1M words. Each of the 9 books whose author has another book in the corpus (Austen, Chesterton, Shakespeare) is held out in turn. Its passages of 50–5,000 words are attributed among all 12 authors using Burrows's Delta, cosine Delta and a linear SVM, each on the 150 most frequent words. Confidence intervals come from a bootstrap over books.

**Real data** (NLTK `gutenberg`). `make run` takes about 20 seconds.

## Main findings

- Accuracy at 50 words: cosine Delta 54%, SVM 38%, Burrows's Delta 11% (chance 8.3%).
- Accuracy at 500 words: 87–90%. At 1,000 words: 96–97%, with every method first above 90% here. At 5,000 words: 100%.
- Cosine Delta is clearly best for short passages.
- A within-book block split (97%) barely inflates accuracy relative to leave-one-book-out (96%) in this corpus.
- Shakespeare is always recognised, which reflects genre (he is the only dramatist). The errors are among the novelists: Austen and Chesterton are mistaken for Edgeworth, Melville or Milton.
- Accuracy is 85% with 50 most frequent words and 95–99% with 100–1,000.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p084/stylo.py` | Tokeniser, chunking, MFW profiles, Burrows/cosine Delta, book-cluster bootstrap |
| `src/p084/pipeline.py` | Leave-one-book-out design, length curve, per-book errors, within-book comparison, MFW sensitivity |
| `tests/` | Tokens and chunks, frequencies, Delta on synthetic authors, bootstrap |
| `paper/` | Manuscript |
