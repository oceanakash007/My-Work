# 089 · How far do hand-crafted features go? CRF NER for Spanish and Dutch (CoNLL-2002)

The model is a linear-chain CRF (CRFsuite) on CoNLL-2002. Feature groups are added cumulatively: word identity, shape and affixes, a ±2 context window, and POS. Evaluation is exact-match entity F1 on the official test sets with sentence-bootstrap CIs, plus per-type F1 and recall for seen versus unseen entity strings.

**Real data** (NLTK `conll2002`). `make run` takes about 4 minutes.

## Main findings

| | Spanish | Dutch |
|---|---|---|
| Most-frequent-tag baseline | 51.8 | 46.9 |
| CRF, word identity | 64.7 | 55.1 |
| + shape/affixes | 75.8 | 73.6 |
| + context | 79.4 | 77.9 |
| + POS (full) | **79.7** | **78.7** |

- Shape and affix features give the largest gain; POS adds under 1 point.
- Recall is 88/93% for entity strings seen in training and 65/64% for unseen ones. Unseen strings make up 38% (Spanish) and 54% (Dutch) of test entities.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p089/ner.py` | Feature extraction by group, IOB span extraction, entity P/R/F1, bootstrap, baseline |
| `src/p089/pipeline.py` | Ablation for both languages, per-type and seen/unseen analysis, figure |
| `tests/` | Span extraction (IOB1/IOB2 edge cases), exact-match scoring, features, baseline |
| `paper/` | Manuscript |
