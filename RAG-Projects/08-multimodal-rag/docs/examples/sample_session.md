# A worked example, captured from a real run

Produced by `scripts/demo.sh` against the committed corpus, offline: no API
key, no network, no spend. Every number below is reproducible with
`mr demo --env test`.

## 1. What the layout parser found

```
documents: 6
pages: 7
blocks: 53
tables: 4
figures: 6
described: 6
charts_read: 4
captions_missing: 0
seconds: 1.786
```

## 2. The six figures, and what was read from their pixels

```
                                        figures                                         
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ label    ┃ document           ┃ page ┃ chart   ┃ conf ┃ caption                      ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Figure 1 │ annual-load-report │ 1    │ line    │ 0.90 │ Figure 1: System peak demand │
│          │                    │      │         │      │ by year (2019-202            │
│ Figure 5 │ capacity-forecast  │ 1    │ line    │ 0.90 │ Figure 5: Central-case       │
│          │                    │      │         │      │ reserve margin, 2024-20      │
│ Figure 6 │ field-survey       │ 1    │ photo   │ 0.00 │ Figure 6: Class 3 pole       │
│          │                    │      │         │      │ condition, typical.          │
│ Figure 3 │ outage-review      │ 1    │ bar     │ 0.94 │ Figure 3: Unplanned outages  │
│          │                    │      │         │      │ by cause, 2024 (We           │
│ Figure 2 │ storage-economics  │ 1    │ bar     │ 0.94 │ Figure 2: Levelised cost by  │
│          │                    │      │         │      │ storage technology           │
│ Figure 4 │ substation-note    │ 1    │ diagram │ 0.00 │ Figure 4: Grangemoor         │
│          │                    │      │         │      │ single-line arrangement.     │
└──────────┴────────────────────┴──────┴─────────┴──────┴──────────────────────────────┘
```

## 3. A question whose answer is in no text block

The word "Pumped" appears in this document, in a round-trip-efficiency
table. Which technology is *cheapest* appears only as five bar heights in
Figure 2 — the image committed beside this file.

```
[Figure 2] shows Pumped with the smallest value. [Section: Storage Economics Review] 
Levelised cost of storage is the metric used throughout this review. It divides the 
whole-life cost of a system by the energy it is expected to deliver over that life, 
which makes technologies with very different capital and cycling profiles comparable on 
one axis. [Section: Storage Economics Review] Round-trip efficiency is reported 
separately from cost because the two do not move together. A technology can be cheap per
delivered megawatt-hour and still be unattractive where the losses fall on a constrained
part of the network.

                                        evidence                                        
┏━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ rank ┃ modality ┃ source                    ┃ matched on ┃ scores                    ┃
┡━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ 0    │ figure   │ Figure 2 p1               │ image      │ text 0.38 / image 0.20 /  │
│      │          │ (storage-economics)       │            │ rerank 0.95               │
│ 1    │ text     │ [Section: Storage         │ text       │ text 0.52 / image 0.00 /  │
│      │          │ Economics Review] p1      │            │ rerank 0.80               │
│      │          │ (storage-economics)       │            │                           │
│ 2    │ text     │ [Section: Storage         │ text       │ text 0.20 / image 0.00 /  │
│      │          │ Economics Review] p1      │            │ rerank 0.40               │
│      │          │ (storage-economics)       │            │                           │
│ 3    │ text     │ [Section: Storage         │ text       │ text 0.18 / image 0.00 /  │
│      │          │ Economics Review] p1      │            │ rerank 0.40               │
│      │          │ (storage-economics)       │            │                           │
│ 4    │ text     │ [Section: Storage         │ text       │ text 0.18 / image 0.00 /  │
│      │          │ Economics Review] p1      │            │ rerank 0.20               │
│      │          │ (storage-economics)       │            │                           │
│ 5    │ text     │ [Section: Storage         │ text       │ text 0.14 / image 0.00 /  │
│      │          │ Economics Review] p1      │            │ rerank 0.20               │
│      │          │ (storage-economics)       │            │                           │
│ 6    │ figure   │ Figure 5 p1               │ image      │ text 0.00 / image 0.23 /  │
│      │          │ (capacity-forecast)       │            │ rerank 0.15               │
│ 7    │ figure   │ Figure 1 p1               │ image      │ text 0.00 / image 0.22 /  │
│      │          │ (annual-load-report)      │            │ rerank 0.15               │
└──────┴──────────┴───────────────────────────┴────────────┴───────────────────────────┘
visual grounding: yes — cited figure, text
  image: 
./08-multimodal-rag/var/cache-test/storage-economics/p1-fig1.png
```

## 4. Why that figure was retrieved

The distinction that matters: the caption sharing a word, or the pixels
matching. They are different bugs with different fixes.

```
  [0] figure  Figure 2                     matched=image    text=0.259 image=0.201
  [1] text    [Section: Storage Economics Review] matched=text     text=0.348 
image=0.000
  [2] text    [Section: Storage Economics Review] matched=text     text=0.277 
image=0.000
  [3] text    [Section: Storage Economics Review] matched=text     text=0.189 
image=0.000
  [4] text    [Section: Storage Economics Review] matched=text     text=0.169 
image=0.000
  [5] text    [Section: Storage Economics Review] matched=text     text=0.153 
image=0.000
  [6] text    [Section: Storage Economics Review] matched=text     text=0.136 
image=0.000
  [7] text    [Section: Distribution Outage Review 2024] matched=text     text=0.062 
image=0.000

joint-space dimensions that matched:
  value_spread       0.3585
```

## 5. The quality gate

```

metric                  score   threshold
abstention               1.000           -
answer_accuracy          1.000       0.900  ok
caption_association      1.000           -
citation_integrity       1.000       1.000  ok
figure_citation_rate     0.406           -
figure_description       1.000           -
layout_fidelity          1.000       0.950  ok
mean_seconds             0.006           -
modality_precision       1.000       0.850  ok
table_structure          1.000       1.000  ok
visual_grounding         1.000       0.900  ok

32 examples (11 image-only), 32 scored, 32 passed, 0 known gap(s), 0.2s

GATE PASSED
```
