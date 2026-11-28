# Phishing URL Detection

**Topic:** Detect phishing websites from URL and page features, handling class imbalance and checking split robustness.

Binary classification of about 235k URLs as phishing or legitimate. Compares Random Forest and Logistic Regression, investigates class imbalance with SMOTE, and checks robustness across 70:30 and 80:20 splits.

## Techniques

- Stratified splitting and scaling
- SMOTE
- Random Forest, Logistic Regression
- ROC / confusion-matrix evaluation
- Feature importance

## Files

- `phishing_url_classification.ipynb`
- `images/`: result figures

## Data

**PhiUSIIL Phishing URL (Website)** dataset, Prasad & Chandra, UCI ML Repository (about 57 MB).

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.

## Results

![fig_confusion_matrices](images/fig_confusion_matrices.png)
![fig_roc_curves_7030](images/fig_roc_curves_7030.png)
![fig_feature_importance](images/fig_feature_importance.png)
