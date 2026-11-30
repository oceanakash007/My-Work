# Evaluating ML Algorithms on Imbalanced Data

**Topic:** Measure how increasing class imbalance affects different classifiers and which metrics stay reliable.

Systematic experiment on synthetic binary datasets with imbalance ratios from 5:1 to 100:1. A Random Forest baseline is compared with resampling methods (ROS, RUS, SMOTE, Borderline-SMOTE) and algorithm-level methods (Balanced Random Forest, EasyEnsemble), evaluated with metrics that stay meaningful under imbalance (G-mean, Cohen's kappa, AUC) using stratified cross-validation.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["make_classification data generators"]
  C["Stratified k-fold CV"]
  D["G-mean / kappa / AUC"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```

## Results

<table>
  <tr>
    <td align="center" width="50%"><img src="images/notebook-output-1.png" alt="Notebook output 1" width="100%"/><br/><sub>Notebook output 1</sub></td>
    <td align="center" width="50%"><img src="images/notebook-output-2.png" alt="Notebook output 2" width="100%"/><br/><sub>Notebook output 2</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="images/notebook-output-3.png" alt="Notebook output 3" width="100%"/><br/><sub>Notebook output 3</sub></td>
  </tr>
</table>

<sub>Figures saved from the executed notebook.</sub>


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
