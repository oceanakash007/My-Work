# Bitcoin (BTC–USD) 2023 Daily Prices with NumPy

**Topic:** Describe Bitcoin price behaviour in Q3 2023 using only vectorised NumPy operations.

Vectorised NumPy analysis (no loops, no pandas) of 2023 BTC–USD closing prices, focused on Q3. Covers descriptive statistics, a time-series plot, daily price changes, a box plot and IQR outlier detection.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["NumPy vectorisation"]
  C["Descriptive statistics"]
  D["IQR outliers"]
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

- NumPy vectorisation
- Descriptive statistics
- IQR outliers
- matplotlib

## Files

- `bitcoin_q3_2023.ipynb`

## Data

BTC–USD daily history for 2023 downloaded from **Yahoo Finance**.

Datasets are **not** stored in this repository. Download them from the source above.

## How to run

Place the dataset files in a `data/` folder next to the notebook, then run all cells in Jupyter.
