# Aggregation Functions on Building Energy Data (R)

**Topic:** Model building energy load with aggregation functions (weighted means, OWA, Choquet) and choose the best model.

Explores the relationship between building characteristics and energy load. Covers transforming variables, then fitting and comparing weighted arithmetic mean, weighted power means, OWA and Choquet-integral aggregation models, and predicting with the best one.

## Techniques

- Data transformation in R
- WAM / WPM / OWA / Choquet fitting
- Model comparison by error metrics

## Files

- `aggregation_analysis.R`
- `images/`: result figures

## Data

**Energy Efficiency** dataset (Tsanas & Xifara, UCI ML Repository), as `ENB.txt`. Fitting uses an aggregation-function helper script (`AggWaFit.R`) that is not included.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Put `ENB.txt` (and the helper script) in the working directory and run `aggregation_analysis.R` in R / RStudio.

## Results

![scatter_plots](images/scatter_plots.png)
![Histogram](images/Histogram.png)
