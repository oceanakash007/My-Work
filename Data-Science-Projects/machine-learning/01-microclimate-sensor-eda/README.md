# Data Wrangling and EDA: Melbourne Microclimate Sensors

**Topic:** Clean, impute, encode and explore real city sensor data to find patterns in air quality, wind and noise.

Cleans and explores city sensor readings (temperature, humidity, wind, PM2.5/PM10, noise). Covers missing-value analysis, skew-aware imputation, PM2.5 vs PM10 distributions and correlation, circular encoding of wind direction, min–max scaling, monthly and location aggregations, and candidate prediction tasks.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["Robust column detection"]
  C["Median/mean imputation by skewness"]
  D["Circular (sin/cos) encoding"]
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

- Robust column detection
- Median/mean imputation by skewness
- Circular (sin/cos) encoding
- Min–max scaling
- Grouped aggregation

## Files

- `microclimate_eda.ipynb`

## Data

**Microclimate sensors data**, City of Melbourne Open Data Portal (CC BY 4.0).

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
