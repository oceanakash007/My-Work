# Mobile Phone Review Recommendation System

**Topic:** Recommend mobile phones to users from historical ratings using popularity-based and collaborative-filtering methods.

Builds product recommendations from about a million mobile-phone ratings. Covers popularity-based recommendations, collaborative filtering with SVD and KNN (user- and item-based), RMSE evaluation, cross-validation, grid-search tuning and top-5 recommendations per user.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["Popularity-based recommender"]
  C["Collaborative filtering (SVD, KNNWithMeans) us"]
  D["Cross-validation and grid search"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```


## Techniques

- Popularity-based recommender
- Collaborative filtering (SVD, KNNWithMeans) using `scikit-surprise`
- Cross-validation and grid search
- Top-N recommendation generation

## Files

- `recommendation_system.ipynb`

## Data

**Phone User Reviews** dataset: six CSV files of smartphone ratings and reviews collected from several review sites (publicly available on Kaggle). Files are about 480 MB in total, so they are not included.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
