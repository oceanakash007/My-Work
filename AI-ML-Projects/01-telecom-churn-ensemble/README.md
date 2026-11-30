# Telecom Customer Churn Prediction (Ensemble Techniques)

**Topic:** Predict customer churn for a telecom company with boosted tree ensembles and an automated model-selection workflow.

Predicts which telecom customers are likely to leave. Two customer tables are merged and cleaned, categorical features are explored with pie charts and encoded, and an XGBoost model is trained and tuned. A second part wraps the steps in reusable functions that train several base models, pick the best one automatically and save it as a pickle file.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["pandas data merging and cleaning"]
  C["Categorical encoding and scaling"]
  D["XGBoost with hyperparameter tuning"]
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
</table>

<sub>Figures saved from the executed notebook.</sub>


## Techniques

- pandas data merging and cleaning
- Categorical encoding and scaling
- XGBoost with hyperparameter tuning
- Automated model selection across Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting and XGBoost
- Model persistence with pickle

## Files

- `telecom_churn_ensemble.ipynb`

## Data

IBM **Telco Customer Churn** sample dataset (publicly available on Kaggle), supplied as two CSV files that are merged on `customerID`.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
