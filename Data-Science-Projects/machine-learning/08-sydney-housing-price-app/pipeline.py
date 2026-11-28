"""
Sydney Housing Price Prediction
Shared pipeline module used by both the notebook and the Streamlit app.

Keeping the feature engineering in one place guarantees the app applies exactly the
same transformations as training — a common source of train/serve skew otherwise.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RANDOM_STATE = 42

# Core columns every record must have (target + key predictors)
REQUIRED = ["property_id", "suburb", "property_type", "bedrooms", "bathrooms",
            "car_spaces", "sale_price", "sale_date"]
NUMERIC_BASE = ["bedrooms", "bathrooms", "car_spaces", "land_size_sqm",
                "internal_area_sqm", "year_built", "distance_to_cbd_km",
                "distance_to_station_km"]
CATEGORICAL = ["suburb", "property_type"]
OPTIONAL_BINARY = ["has_pool", "is_renovated"]

# The 7 inputs exposed in the Streamlit UI
UI_FEATURES = ["suburb", "property_type", "bedrooms", "bathrooms",
               "car_spaces", "land_size_sqm", "distance_to_cbd_km"]


def load_data(path: str) -> pd.DataFrame:
    """Load the collected dataset and coerce types defensively."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # strip stray currency formatting if the collector left any in
    if df["sale_price"].dtype == object:
        df["sale_price"] = (df["sale_price"].astype(str)
                            .str.replace(r"[^0-9.]", "", regex=True)
                            .replace("", np.nan).astype(float))

    for c in NUMERIC_BASE + OPTIONAL_BINARY:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip().str.title()

    df = df[df["sale_price"].notna() & (df["sale_price"] > 0)].copy()
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive features. Each is motivated in Part 2 of the notebook."""
    out = df.copy()

    # Recency: the market moves, so when a sale happened is itself a predictor.
    if out["sale_date"].notna().any():
        newest = out["sale_date"].max()
        out["months_since_sale"] = ((newest - out["sale_date"]).dt.days / 30.44).round(1)
    else:
        out["months_since_sale"] = 0.0

    # Total rooms: bedrooms and bathrooms are correlated; their sum is a cleaner
    # proxy for overall dwelling scale than either alone.
    out["total_rooms"] = out["bedrooms"].fillna(0) + out["bathrooms"].fillna(0)

    # Property age at sale — condition and style both track construction era.
    if "year_built" in out.columns:
        yr = out["sale_date"].dt.year.fillna(out["sale_date"].dt.year.median())
        out["property_age"] = (yr - out["year_built"]).clip(lower=0)
    else:
        out["property_age"] = np.nan

    # Land efficiency: how much block each bedroom commands. Separates a compact
    # 4-bed on 300sqm from a sprawling 4-bed on 900sqm.
    if "land_size_sqm" in out.columns:
        out["land_per_room"] = out["land_size_sqm"] / out["total_rooms"].replace(0, np.nan)
    else:
        out["land_per_room"] = np.nan

    # Units have no land; encoding that explicitly stops the imputer inventing a value.
    out["is_unit"] = (out["property_type"].str.lower() == "unit").astype(int)

    return out


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature names actually present and usable."""
    engineered = ["months_since_sale", "total_rooms", "property_age",
                  "land_per_room", "is_unit"]
    numeric = [c for c in NUMERIC_BASE + engineered + OPTIONAL_BINARY
               if c in df.columns and df[c].notna().sum() >= max(10, 0.2 * len(df))]
    categorical = [c for c in CATEGORICAL if c in df.columns]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str]):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder

    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:                       # scikit-learn < 1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("ohe", ohe)])

    return ColumnTransformer([("num", num_pipe, numeric),
                              ("cat", cat_pipe, categorical)])


def get_models(random_state: int = RANDOM_STATE) -> dict:
    """The three modelling approaches compared in Part 3.

    Chosen to span the bias-variance spectrum rather than to be three variants of
    one idea:
      Ridge  - regularised linear; high bias, low variance, fully interpretable
      RandomForest - bagged trees; captures interactions, resists overfitting
      GradientBoosting - sequential trees; lowest bias, highest overfitting risk
    """
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    return {
        "Ridge Regression": Ridge(alpha=1.0, random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=random_state, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=random_state),
    }


def evaluate_cv(model, X, y, n_splits: int = 5, random_state: int = RANDOM_STATE) -> dict:
    """K-fold CV reporting RMSE, MAE, R2 and MAPE on held-out folds."""
    from sklearn.model_selection import KFold
    from sklearn.base import clone
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rmse, mae, r2, mape, train_r2 = [], [], [], [], []

    for tr, te in kf.split(X):
        m = clone(model)
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        rmse.append(np.sqrt(mean_squared_error(y.iloc[te], p)))
        mae.append(mean_absolute_error(y.iloc[te], p))
        r2.append(r2_score(y.iloc[te], p))
        mape.append(np.mean(np.abs((y.iloc[te] - p) / y.iloc[te])) * 100)
        train_r2.append(r2_score(y.iloc[tr], m.predict(X.iloc[tr])))

    return {"RMSE": np.mean(rmse), "MAE": np.mean(mae), "R2": np.mean(r2),
            "MAPE_%": np.mean(mape), "Train_R2": np.mean(train_r2),
            "R2_std": np.std(r2),
            "Overfit_gap": np.mean(train_r2) - np.mean(r2)}
