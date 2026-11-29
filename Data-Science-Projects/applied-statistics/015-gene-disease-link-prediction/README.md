# 015 · Gene–disease link prediction, and why this network fools it

1,018,047 gene–disease links (3,659 genes × 8,250 diseases) from the R
`MedDataSets::edgar_df` dataset. The project started as a link-prediction
benchmark and became a **data-quality audit**: most diseases share their
exact gene set with other diseases, often because of a single word in the name.

**Real data.** Every number is produced by `make run` (about a minute).

## Main findings

- Only **1,516** distinct gene sets among 8,250 diseases; 97% of diseases with
  ≥5 genes have an exact twin.
- 69 keyword templates hold **86%** of all links. Example: 428 names containing
  "syndrome" (Marfan, Aarskog, …) share the same 801 genes.
- Canonical genes (CFTR, HTT, FBN1, DMD, HBB, …) are all present, but buried in
  gene sets of median size 138 (haemophilia A: 3,381 genes).
- Link prediction looks near-perfect on the raw network (kNN recall@50 0.888).
  Removing templates makes it *look better* (0.970). Only deduplication
  removes the leakage: best recall@50 0.715, average precision roughly halves.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p015/net.py` | Template and duplicate detection, Jaccard twins, train/test split, five link-prediction scorers, ranking metrics |
| `src/p015/pipeline.py` | Audit, face validity, three evaluation scenarios, tables and figures |
| `tests/` | Template detection, split integrity, metric correctness, block-structure recovery |
| `paper/` | Manuscript |

## Recommendation

Do not use this dataset for biological inference. For link-prediction
benchmarks, always use duplicate-aware evaluation.
