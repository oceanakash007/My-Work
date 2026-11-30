# Linear Programming and Game Theory (R)

**Topic:** Optimise a production blend with linear programming and solve a two-player zero-sum game.

Two optimisation models solved with `lpSolve`: a blending/production-planning linear programme that maximises profit under supply and quality constraints, and a two-player zero-sum game whose optimal mixed strategies and game value come from solving each player's linear programme.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["Linear programming formulation"]
  C["lpSolve"]
  D["Zero-sum games and mixed strategies"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```


## Techniques

- Linear programming formulation
- `lpSolve`
- Zero-sum games and mixed strategies

## Files

- `lp_and_game_theory.R`

## Data

No dataset: all parameters are defined in the script.

## How to run

`install.packages("lpSolve")`, then run `lp_and_game_theory.R`.
