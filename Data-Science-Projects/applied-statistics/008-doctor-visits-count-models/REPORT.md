# Technical report 008: choosing a count model for physician visits

## Question

Which count model describes physician visits best, and does the choice
change the estimated effect of cost sharing?

## Data

RAND HIE: 20,186 person-years. No person id in the file; reconstructed from
consecutive rows with identical fixed characteristics and age + 1 (7,160
persons; 62% with the expected 3 or 5 records).

## Method

Six models, same covariates. AIC, BIC, Vuong; observed vs expected counts;
5-fold CV grouped by person with log score; cluster bootstrap of persons.
Predicted mean visits under free care and 95% coinsurance.

## Results

| Model | BIC | CV log score vs NB2 | Policy change |
|---|---|---|---|
| Poisson | 120,119 | −0.862 | −19.2% |
| NB2 | 85,700 | 0 | −23.0% |
| ZIP | 107,452 | −0.545 | −18.0% |
| ZINB | 85,284 | +0.013 | −16.4% |
| Hurdle NB2 | 84,886 | +0.023 | −17.6% |
| Latent class NB2 | 84,812 | +0.025 | −21.6% |

## What this means

Use a flexible model (latent class or hurdle NB) for distributional questions;
for average policy effects any of the standard models gives a similar answer.

## Limitations

Reconstructed person ids; no bootstrap for the slow models; two latent classes only.
