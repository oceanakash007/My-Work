# Neural Networks: Fashion-MNIST MLP Depth vs Width

**Topic:** Find how neural-network depth and width affect clothing-image classification accuracy and training cost.

Studies how the depth (2–10 hidden layers) and width (20–200 neurons) of a multi-layer perceptron affect accuracy, training time and overfitting on Fashion-MNIST. Ends with activation/solver/L2 tuning and error analysis of the best model.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["scikit-learn MLPClassifier"]
  C["Stratified subsampling"]
  D["Depth / width experiments"]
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
    <td align="center" width="50%"><img src="images/notebook-output-4.png" alt="Notebook output 4" width="100%"/><br/><sub>Notebook output 4</sub></td>
  </tr>
</table>

<sub>Figures saved from the executed notebook.</sub>


## Techniques

- scikit-learn MLPClassifier
- Stratified subsampling
- Depth / width experiments
- Hyperparameter tuning
- Confusion-matrix error analysis

## Files

- `fashion_mnist_mlp.ipynb`

## Data

**Fashion-MNIST** (Xiao, Rasul & Vollgraf, 2017; Kaggle CSV version `fashion-mnist_train.csv` / `fashion-mnist_test.csv`).

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
