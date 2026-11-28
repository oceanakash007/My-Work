# Support Vector Machines: Bank Marketing

**Topic:** Predict whether a bank client will subscribe to a term deposit using linear and kernel SVMs on imbalanced data.

Predicts term-deposit subscription with SVMs. Covers a linear baseline, sensitivity to the C parameter (margin width and support-vector count), RBF and polynomial kernels with GridSearchCV, support-vector interpretation and class-imbalance remedies.

## Techniques

- Preprocessing pipeline
- Linear / RBF / polynomial SVM
- GridSearchCV
- Class weighting for imbalance
- Precision–recall analysis

## Files

- `bank_marketing_svm.ipynb`
- `images/`: result figures

## Data

**Bank Marketing** dataset (`bank-additional-full.csv`), Moro, Rita & Cortez, UCI ML Repository.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.

## Results

![fig1_class_distribution](images/fig1_class_distribution.png)
![fig2_q1_baseline_metrics](images/fig2_q1_baseline_metrics.png)
