# Weekly Salary, Income Tax and Withholding Tax

**Topic:** Calculate income tax, withholding and refunds for simulated weekly salaries, including the effect of superannuation.

Simulates weekly salaries for ten people and calculates annual income tax, weekly PAYG withholding and refunds under Australian resident tax rates. Then shows the effect of employer-paid before-tax superannuation.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["Base Python functions"]
  C["Progressive tax brackets"]
  D["Linear withholding formulas"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```


## Techniques

- Base Python functions
- Progressive tax brackets
- Linear withholding formulas

## Files

- `salary_tax_analysis.ipynb`

## Data

Synthetic: salaries drawn from a normal distribution. Tax rates are from the Australian Taxation Office (2023–24 resident rates).

## How to run

Run all cells. No external data is needed.
