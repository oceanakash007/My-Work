# Reproducing and Extending a Stacking-Based Heart Disease Study

**Topic:** Re-test a published heart-disease prediction result, expose data leakage, and propose a sounder stacking method.

Reproduces a published stacking ensemble that reported 98.5% accuracy for heart-attack prediction. A controlled experiment shows the figure is consistent with leakage from duplicated patient records: about 0.976 with duplicates, but about 0.83 on the 303 unique patients. A leakage-aware calibrated stacking method improves on the reproduced baseline (0.8273 to 0.8384 mean accuracy over repeated CV; Wilcoxon p ≈ 0.03).

Paper reproduced: M. Bhagat, A. Sharma and P. Agarwal, "An efficient stacking-based ensemble technique for early heart attack prediction," *Multimedia Tools and Applications*, 2025.

## Techniques

- Paper reproduction
- Data-leakage diagnosis
- Repeated stratified CV
- Stacking ensembles and probability calibration
- Statistical significance testing

## Files

- `heart_disease_stacking.ipynb`
- `run_prop_rep.py`
- `images/`: result figures

## Data

**Heart Disease (Cleveland)** database, Janosi, Steinbrunn, Pfisterer & Detrano, UCI ML Repository (doi:10.24432/C52P4X, CC BY 4.0). The 1,025-row Kaggle `heart.csv` was also used for the duplication experiment.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.

## Results

![fig1_leakage](images/fig1_leakage.png)
![fig2_inflation](images/fig2_inflation.png)
![fig4_headline](images/fig4_headline.png)
