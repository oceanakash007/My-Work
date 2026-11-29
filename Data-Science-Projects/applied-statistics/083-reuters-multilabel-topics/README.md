# 083 · The long tail in multi-label text classification: Reuters-21578

ModApte split (7,769 train / 3,019 test, 90 categories). One-vs-rest linear SVM on TF-IDF; default vs
cross-validated per-label thresholds; F1 by label frequency.

**Real data** (NLTK `reuters`). `make run` ~20 seconds.

## Main findings

- Top 10 categories = 75% of assignments; 30 categories have <10 training docs.
- Default threshold: micro-F1 0.855, macro-F1 0.378; 37 categories with F1 = 0; 9.7% of docs unlabelled.
- Tuned thresholds: macro-F1 0.536 (micro 0.835); rare-category mean F1 0.03 → 0.23.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p083/thresh.py` | Per-label F1-optimal threshold |
| `src/p083/pipeline.py` | Features, OvR SVM, decision rules, frequency analysis, figure |
| `tests/` | Threshold selection |
| `paper/` | Manuscript |
