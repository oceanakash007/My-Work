# Report · 015 Gene–disease link prediction and network audit

## Question
How well can held-out gene–disease links be predicted from network structure,
and does the network support that question?

## Audit
- 1,038,340 rows → 1,018,047 unique links; 3,659 genes, 8,250 diseases.
- 113 diseases linked to >1,000 genes; "Hemoglobin E Trait" to 3,470 (95% of genes).
- 69 templates (≥5 diseases sharing an identical ≥50-gene set) cover 28.7% of
  diseases and 86.3% of links; each template is tied to a shared word
  ("of", "syndrome", "disease", "deficiency", "type", "and").
- 1,516 distinct gene sets; 97.1% of evaluable diseases have an exact twin.
- 10/10 canonical disorders contain their causal gene; median set size 138.

## Link prediction (recall@50, 20% held-out links per disease)

| Model | Raw | Templates removed | Deduplicated |
|---|---|---|---|
| Gene popularity | 0.081 | 0.089 | 0.060 |
| Disease kNN | 0.888 | 0.970 | 0.687 |
| Gene cosine | 0.606 | 0.695 | 0.442 |
| Resource allocation | 0.872 | 0.970 | 0.715 |
| Truncated SVD | 0.686 | 0.661 | 0.559 |

## Interpretation
Copying from identical twins drives apparent accuracy. Duplicate-aware
evaluation is essential, and residual near-duplication means even 0.715 is optimistic.

## Limitations
Source provenance unavailable; near-duplicates and supersets not removed;
no comparison with a curated resource.
