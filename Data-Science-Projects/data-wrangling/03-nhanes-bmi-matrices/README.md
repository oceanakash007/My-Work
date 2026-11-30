# NumPy Matrices: NHANES Body Measurements

**Topic:** Compare male and female BMI distributions and correlations between body measurements using NumPy matrices.

Matrix-based analysis of adult male and female body measurements: BMI computation, histograms and box plots, summary statistics, a scatterplot matrix, Pearson and Spearman correlation heatmaps, and z-score standardisation.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["NumPy matrices"]
  C["SciPy statistics"]
  D["Correlation analysis"]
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

- NumPy matrices
- SciPy statistics
- Correlation analysis
- Standardisation

## Files

- `nhanes_bmi_analysis.ipynb`

## Data

**NHANES** adult body-measurement data (CDC National Health and Nutrition Examination Survey), male and female files.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
