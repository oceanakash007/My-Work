# "Customers also bought" recommendations (Amazon Reviews 2023)

A recommendation pipeline that learns which products are bought together,
compares three models against popularity baselines on a time-based split, and
serves the result through an API. One command reproduces every number and
figure.

> **Status of the results.** The code has been run end to end on a synthetic
> sample in the dataset's file layout, and all tests pass. It has **not** yet
> been run on the real Amazon data. The numbers under `reports/` from the
> sample prove the code works; they are not findings. See [REPORT.md](REPORT.md).

## What you get

| Piece | Where | What it does |
|---|---|---|
| Data loading | `src/recsys/data.py` | Reads rating CSVs or raw review JSONL in chunks; de-duplication; k-core; synthetic sample |
| Split | `src/recsys/split.py` | Global chronological split; evaluation set that keeps new items in the denominator |
| Models | `src/recsys/models.py` | Popularity, item-kNN, EASE, SVD (numpy and scipy only) |
| Evaluation | `src/recsys/evaluate.py` | NDCG, recall, hit rate, coverage, bootstrap intervals |
| Pipeline | `src/recsys/pipeline.py` | Tunes on validation, tests once, writes figures and the similar-items table |
| API | `src/recsys/serve.py` | `/similar/{item}` and `/recommend` endpoints |
| Tests | `tests/` | Cleaning, split, metric, model and API tests |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install        # pip install -e ".[dev]"
make sample         # about 227k synthetic interactions -> data/reviews_sample.csv
make run            # full pipeline, about 15 seconds on the sample
make test           # 12 tests
```

## Run on the real data

1. Go to <https://amazon-reviews-2023.github.io/> and download one category.
   The 5-core "rating only" file (`<Category>.csv.gz`) is the easiest start;
   the raw review file (`<Category>.jsonl.gz`) also works.
2. In `config.yaml`, set `data.path` to the file.
3. Optional: set `split.cutoffs` to the dataset's official time cutoffs
   (`[1628643414042, 1658002729837]`) to match its published split.
4. `make run`

The full dataset has 571.54 million reviews across 33 categories; a single
large category such as Electronics has 43.9 million. Memory and run time on
real data have not been measured. Start with a small category (for example
`All_Beauty`), then move up. Three settings control cost:

- `evaluation.max_eval_users` caps how many users are scored.
- `models.ease.max_items` caps the dense matrix EASE needs (10,000 items is
  about 2 GB at peak; cost grows with the square of this number).
- Item-kNN works in blocks sized to the catalogue, so its memory stays bounded.

## Outputs

| File | Content |
|---|---|
| `reports/results.md` | Results table, generated from the run (never typed by hand) |
| `reports/metrics.json` | Every metric, the tuning log, split sizes, runtime |
| `reports/figures/*.png` | NDCG by model, accuracy against coverage, recall by history length |
| `reports/config_used.yaml` | Exact configuration of the run |
| `models/model.joblib` | Top-50 similar items per item, item ids, popularity fallback |

## Use the API

```bash
make serve
curl "localhost:8000/similar/B000000012?k=5"
curl -X POST localhost:8000/recommend -H 'content-type: application/json' \
     -d '{"items": ["B000000012", "B000000345"], "k": 10}'
```

Responses list `item_id` and `score`, say whether they are `personalised` or a
`popular_fallback`, and name any item ids the model has never seen.

## Design decisions that matter

- **Global time split, not leave-one-out.** Holding out each user's last
  purchase lets a model train on events that happened after other users' test
  purchases. Here everything before one date is training and everything after
  is test, as in production.
- **New items stay in the score.** Purchases of items that did not exist in
  the training period cannot be predicted by these models. They are counted
  as misses for every model, and their share is reported.
- **Popularity is the bar.** "Recommend the best sellers" is hard to beat on
  shopping data. Two popularity baselines are included, and lift is reported
  against the better one.
- **Tuned on validation, tested once.** Settings and the choice of model are
  made on the validation period. The test period is used for the final table.
- **Accuracy is not the only axis.** Catalogue coverage is reported, because a
  model that only recommends best sellers adds little.
- **A review is treated as a purchase.** Ratings are ignored by default
  (`min_rating: 0`); raise it to count only liked items.

## Configuration

Everything is in `config.yaml`: data path, rating filter, k-core, split,
model grids, evaluation size, bootstrap size and the random seed (42).

## Data and licence notes

Amazon Reviews 2023 was collected by the McAuley Lab (Hou et al., 2024). Check
the dataset page for terms of use before commercial work. The data files are
not included in this repository.
