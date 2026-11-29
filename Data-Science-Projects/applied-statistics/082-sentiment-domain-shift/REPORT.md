# Report · 082 Sentiment domain shift

| Model | Balanced acc. | AUC |
|---|---|---|
| Movie-trained (0.5) | 66.0 | 0.716 |
| Opinion lexicon | 65.4 | 0.758 |
| In-domain (1,815 labels) | 76.7 | 0.856 |

Learning curve (target-only / combined): 50 → 53.9/63.8; 100 → 58.5/65.8; 250 → 62.5/66.6; 500 → 66.3/68.1; 1000 → 71.5/72.7.
