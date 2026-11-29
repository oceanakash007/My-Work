### Leave-one-book-out attribution accuracy (percent) among 12 candidate authors

| Passage length (words) | Test chunks | Burrows Delta | Cosine Delta | Linear SVM |
|---|---|---|---|---|
| 50 | 360 | 10.6 | 53.6 | 37.5 |
| 100 | 360 | 36.1 | 62.8 | 48.3 |
| 250 | 360 | 74.2 | 77.2 | 71.9 |
| 500 | 355 | 86.6 | 90.0 | 89.7 |
| 1,000 | 306 | 95.8 | 95.8 | 96.8 |
| 2,000 | 257 | 97.7 | 98.6 | 99.4 |
| 5,000 | 124 | 100.0 | 100.0 | 100.0 |

_Mean over the 9 held-out books of the share of chunks attributed to the true author; 150 most frequent words; chance = 8.3 percent._

### Per-book accuracy, Cosine Delta, 1,000-word passages

| Held-out book | Chunks | Accuracy (%) | Most common wrong attribution |
|---|---|---|---|
| austen-emma | 40 | 95 | edgeworth |
| austen-persuasion | 40 | 98 | edgeworth |
| austen-sense | 40 | 95 | milton |
| chesterton-ball | 40 | 90 | melville |
| chesterton-brown | 40 | 95 | melville |
| chesterton-thursday | 40 | 90 | edgeworth |
| shakespeare-caesar | 20 | 100 | none |
| shakespeare-hamlet | 29 | 100 | none |
| shakespeare-macbeth | 17 | 100 | none |

### Sensitivity to the number of most frequent words (cosine Delta, 1,000-word passages)

| MFW | Accuracy (%) | 95% CI |
|---|---|---|
| 50 | 85.3 | 79--92 |
| 100 | 94.9 | 92--98 |
| 150 | 95.8 | 93--98 |
| 300 | 97.2 | 96--99 |
| 500 | 97.2 | 95--99 |
| 1000 | 98.9 | 98--100 |

### Key quantities

| Quantity | Value |
|---|---|
| n_books | 18 |
| n_authors | 12 |
| n_test_books | 9 |
| n_tokens | 2,118,937 |
| bur_50 | 11 |
| bur_50_ci | 11 (95% CI 4 to 19) |
| bur_100 | 36 |
| bur_100_ci | 36 (95% CI 24 to 51) |
| bur_250 | 74 |
| bur_250_ci | 74 (95% CI 65 to 85) |
| bur_500 | 87 |
| bur_500_ci | 87 (95% CI 80 to 94) |
| bur_1000 | 96 |
| bur_1000_ci | 96 (95% CI 94 to 98) |
| bur_2000 | 98 |
| bur_2000_ci | 98 (95% CI 96 to 99) |
| bur_5000 | 100 |
| bur_5000_ci | 100 (95% CI 100 to 100) |
| bur_minlen | 1,000 |
| cos_50 | 54 |
| cos_50_ci | 54 (95% CI 41 to 65) |
| cos_100 | 63 |
| cos_100_ci | 63 (95% CI 52 to 74) |
| cos_250 | 77 |
| cos_250_ci | 77 (95% CI 66 to 88) |
| cos_500 | 90 |
| cos_500_ci | 90 (95% CI 84 to 96) |
| cos_1000 | 96 |
| cos_1000_ci | 96 (95% CI 93 to 98) |
| cos_2000 | 99 |
| cos_2000_ci | 99 (95% CI 97 to 100) |
| cos_5000 | 100 |
| cos_5000_ci | 100 (95% CI 100 to 100) |
| cos_minlen | 1,000 |
| svm_50 | 38 |
| svm_50_ci | 38 (95% CI 32 to 44) |
| svm_100 | 48 |
| svm_100_ci | 48 (95% CI 44 to 52) |
| svm_250 | 72 |
| svm_250_ci | 72 (95% CI 67 to 75) |
| svm_500 | 90 |
| svm_500_ci | 90 (95% CI 85 to 94) |
| svm_1000 | 97 |
| svm_1000_ci | 97 (95% CI 95 to 98) |
| svm_2000 | 99 |
| svm_2000_ci | 99 (95% CI 99 to 100) |
| svm_5000 | 100 |
| svm_5000_ci | 100 (95% CI 100 to 100) |
| svm_minlen | 1,000 |
| chance | 8.3 |
| worst_book_acc | 90 |
| within | 97 |
| within_ci | 97 (95% CI 95 to 99) |
| mfw_min_acc | 85 |
| mfw_max_acc | 99 |
| runtime_min | 0.3 |
