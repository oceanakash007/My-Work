# Clustering and PCA: Obesity Levels and Gene Expression

**Topic:** Group people by lifestyle-related obesity factors and reduce very high-dimensional gene data with PCA.

Unsupervised learning study. Covers choosing k with the silhouette coefficient, K-Means vs K-Means++, stability over 50 runs, DBSCAN with a k-distance plot, PCA variance analysis on high-dimensional gene-expression data, and whether PCA improves clustering.

## Techniques

- Encoding and standardisation
- K-Means / K-Means++
- DBSCAN
- PCA and explained variance
- Silhouette, Davies–Bouldin, ARI

## Files

- `clustering_pca.ipynb`
- `images/`: result figures

## Data

**Estimation of Obesity Levels Based on Eating Habits and Physical Condition** (UCI ML Repository) and **Gene Expression Cancer RNA-Seq / TCGA-PANCAN** (UCI ML Repository).

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.

## Results

![fig1_silhouette](images/fig1_silhouette.png)
![fig5_dbscan_vs_kmeans](images/fig5_dbscan_vs_kmeans.png)
![fig6_pca3d](images/fig6_pca3d.png)
