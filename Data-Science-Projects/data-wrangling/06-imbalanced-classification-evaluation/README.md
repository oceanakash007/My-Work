# Evaluating ML Algorithms on Imbalanced Data

**Topic:** Measure how increasing class imbalance affects different classifiers and which metrics stay reliable.

Systematic experiment: synthetic binary datasets with imbalance ratios from balanced to extreme, standard and imbalance-aware classifiers (Logistic Regression, Decision Tree, Random Forest, Balanced Random Forest, EasyEnsemble, RUSBoost), and evaluation with metrics that stay meaningful under imbalance (G-mean, Cohen's kappa, AUC) using stratified cross-validation.

## Techniques

- `make_classification` data generators
- Stratified k-fold CV
- G-mean / kappa / AUC
- Statistical comparison

## Files

- `imbalanced_evaluation.ipynb`

## Data

Synthetic data generated in the notebook (no download needed).

## How to run

Run all cells. No external data is needed.
