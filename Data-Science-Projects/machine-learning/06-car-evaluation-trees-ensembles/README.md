# Decision Trees and Ensembles: Car Evaluation

**Topic:** Predict car acceptability and compare a single decision tree with bagging and boosting ensembles.

Predicts car acceptability with decision trees, Random Forest (bagging) and AdaBoost (boosting). Includes a hand-derived Gini reduction at the root split and a depth sweep showing the bias–variance trade-off.

## Techniques

- Ordinal encoding
- Decision tree visualisation and Gini
- Depth vs over/under-fitting
- Random Forest with OOB score
- AdaBoost
- Model comparison

## Files

- `car_evaluation_trees.ipynb`
- `images/`: result figures

## Data

**Car Evaluation** dataset, M. Bohanec, 1997, UCI ML Repository.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.

## Results

![fig3_tree_structure](images/fig3_tree_structure.png)
![fig4_depth_complexity](images/fig4_depth_complexity.png)
![fig7_model_comparison](images/fig7_model_comparison.png)
