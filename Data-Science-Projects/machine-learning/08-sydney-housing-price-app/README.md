# Sydney Housing Price Prediction and Decision Support App

**Topic:** Estimate Sydney house sale prices from collected listings and deliver the model as an interactive web app.

Predicts residential sale prices across three contrasting Sydney suburbs. Covers data-quality and bias analysis, feature engineering, Ridge, Random Forest and Gradient Boosting compared with 5-fold CV, investigation of the worst predictions, comparison of model vs human vs LLM estimates, and a deployed **Streamlit** app.

## Techniques

- Feature engineering shared between notebook and app (`pipeline.py`)
- Ridge, Random Forest and Gradient Boosting regressors with 5-fold CV
- Error analysis
- Streamlit decision-support app (`app.py`)

## Files

- `app.py`
- `housing_price_analysis.ipynb`
- `pipeline.py`
- `images/`: result figures

## Data

Self-collected dataset of recently sold properties, recorded by hand from public sold listings on realestate.com.au and domain.com.au (suburb, type, bedrooms, bathrooms, parking, land size, sale price, sale date, etc.). The dataset itself is not published.

## How to run

Run the notebook top to bottom with `data/sydney_housing_data.csv` in place. It exports `model_artifact.joblib`. Then start the app with `streamlit run app.py`.

## Results

![fig4_model_comparison](images/fig4_model_comparison.png)
![fig5_predictions](images/fig5_predictions.png)
![fig6_importance](images/fig6_importance.png)
