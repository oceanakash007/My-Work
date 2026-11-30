# pandas: NYC Airport Weather (2013)

**Topic:** Analyse wind patterns at three New York airports with pandas, including unit conversion and outlier handling.

Converts hourly weather at LGA, JFK and EWR airports to SI units, computes daily and monthly mean wind speeds, finds the ten windiest days, treats an extreme outlier, and compares the three airports.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["pandas datetime handling"]
  C["Unit conversion"]
  D["groupby aggregation"]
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

- pandas datetime handling
- Unit conversion
- groupby aggregation
- IQR outlier treatment
- Time-series plotting

## Files

- `nyc_weather_pandas.ipynb`

## Data

`weather` table from the **nycflights13** dataset (hourly 2013 weather for the three New York airports).

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
