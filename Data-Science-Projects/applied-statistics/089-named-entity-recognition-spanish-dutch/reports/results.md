### CoNLL-2002 data used (training and final test sets)

| Language | Training sentences | Training tokens | Training entities | Test sentences | Test entities |
|---|---|---|---|---|---|
| Spanish | 8,323 | 264,715 | 18,798 | 1,517 | 3,559 |
| Dutch | 15,806 | 202,644 | 13,344 | 5,195 | 3,941 |

_Document-start markers removed. The development sets were not used._

### Entity-level F1 (percent) on the CoNLL-2002 test sets as feature groups are added

| Language | Features | F1 | 95% CI |
|---|---|---|---|
| Spanish | Most frequent tag per word | 51.8 | 49.6--53.7 |
| Spanish | Word identity | 64.7 | 62.7--66.7 |
| Spanish | + shape and affixes | 75.8 | 74.1--77.5 |
| Spanish | + context window | 79.4 | 77.7--81.0 |
| Spanish | + part of speech | 79.7 | 78.1--81.2 |
| Dutch | Most frequent tag per word | 46.9 | 45.1--48.8 |
| Dutch | Word identity | 55.1 | 53.4--56.8 |
| Dutch | + shape and affixes | 73.6 | 71.7--75.5 |
| Dutch | + context window | 77.9 | 76.2--79.5 |
| Dutch | + part of speech | 78.7 | 77.0--80.4 |

_Linear-chain CRF (L1 = L2 = 0.1). Exact span and type match required. CI: sentence bootstrap._

### Entity-level F1 (percent) by type, full feature set

| Type | Dutch | Spanish |
|---|---|---|
| LOC | 82.8 | 79.1 |
| MISC | 76.5 | 59.8 |
| ORG | 72.7 | 79.7 |
| PER | 82.5 | 88.3 |

### Recall of test entities whose exact string did or did not occur as an entity in training (full model)

| Language | Entity string in training data | Test entities | Share (%) | Recall (%) |
|---|---|---|---|---|
| Spanish | Yes | 2,214 | 62 | 88 |
| Spanish | No | 1,345 | 38 | 65 |
| Dutch | Yes | 1,797 | 46 | 93 |
| Dutch | No | 2,144 | 54 | 64 |

### Key quantities

| Quantity | Value |
|---|---|
| esp_ent_te | 3,559 |
| esp_base | 51.8 |
| esp_f0 | 64.7 |
| esp_f0_ci | 64.7 (95% CI 62.7 to 66.7) |
| esp_f1 | 75.8 |
| esp_f1_ci | 75.8 (95% CI 74.1 to 77.5) |
| esp_f2 | 79.4 |
| esp_f2_ci | 79.4 (95% CI 77.7 to 81.0) |
| esp_f3 | 79.7 |
| esp_f3_ci | 79.7 (95% CI 78.1 to 81.2) |
| esp_p | 80.2 |
| esp_r | 79.2 |
| esp_unseen_share | 38 |
| esp_rec_seen | 88 |
| esp_rec_unseen | 65 |
| esp_mf_p | 51 |
| ned_ent_te | 3,941 |
| ned_base | 46.9 |
| ned_f0 | 55.1 |
| ned_f0_ci | 55.1 (95% CI 53.4 to 56.8) |
| ned_f1 | 73.6 |
| ned_f1_ci | 73.6 (95% CI 71.7 to 75.5) |
| ned_f2 | 77.9 |
| ned_f2_ci | 77.9 (95% CI 76.2 to 79.5) |
| ned_f3 | 78.7 |
| ned_f3_ci | 78.7 (95% CI 77.0 to 80.4) |
| ned_p | 80.3 |
| ned_r | 77.2 |
| ned_unseen_share | 54 |
| ned_rec_seen | 93 |
| ned_rec_unseen | 64 |
| ned_mf_p | 57 |
| esp_loc | 79 |
| ned_loc | 83 |
| esp_misc | 60 |
| ned_misc | 77 |
| esp_org | 80 |
| ned_org | 73 |
| esp_per | 88 |
| ned_per | 83 |
| runtime_min | 4.0 |
