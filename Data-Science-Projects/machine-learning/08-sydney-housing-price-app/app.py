"""
Sydney Housing Price Decision Support System
Streamlit prototype.

Run with:   streamlit run app.py
Requires:   model_artifact.joblib  (exported by the final cell of the notebook)
            pipeline.py            (shared feature engineering)

The UI exposes 7 inputs, kept deliberately small: the key features
the model uses and that a user can reasonably supply. Every other feature the model
needs is filled from the training-set median, so the user is never asked for something
like "months since sale" that they could not sensibly answer.
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib

from pipeline import engineer_features

ARTIFACT = "model_artifact.joblib"

st.set_page_config(page_title="Sydney Housing Price Estimator",
                   page_icon="🏠", layout="wide")


# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifact(path: str):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def build_row(art: dict, ui: dict) -> pd.DataFrame:
    """Assemble one model-ready row from the 7 UI inputs.

    Features the user was not asked for are filled from the training median, so the
    row always has exactly the columns the fitted pipeline expects.
    """
    row = dict(art["defaults"])
    row.update(ui)

    # Recreate the engineered features the pipeline was trained on.
    row["total_rooms"] = ui.get("bedrooms", 0) + ui.get("bathrooms", 0)
    row["is_unit"] = int(str(ui.get("property_type", "")).lower() == "unit")
    if ui.get("land_size_sqm") and row["total_rooms"]:
        row["land_per_room"] = ui["land_size_sqm"] / row["total_rooms"]
    row["months_since_sale"] = 0.0        # value it at today's market

    frame = pd.DataFrame([row])
    for col in art["numeric"] + art["categorical"]:
        if col not in frame.columns:
            frame[col] = np.nan
    return frame[art["numeric"] + art["categorical"]]


# ----------------------------------------------------------------------------
art = load_artifact(ARTIFACT)

st.title("🏠 Sydney Housing Price Estimator")
st.caption("Decision support prototype")

if art is None:
    st.error(
        f"**`{ARTIFACT}` not found.**\n\n"
        "Run every cell of `housing_price_analysis.ipynb` first — the final cell "
        "exports the model artifact this app loads."
    )
    st.stop()

m = art["metrics"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", art["model_name"])
c2.metric("Cross-validated R²", f"{m['cv_r2']:.3f}")
c3.metric("Held-out R²", f"{m['test_r2']:.3f}")
c4.metric("Typical error (MAE)", f"${m['test_mae']:,.0f}")

st.divider()
tab_single, tab_batch, tab_about = st.tabs(
    ["Single property", "Batch upload (CSV)", "About this model"])

# ----------------------------- single ---------------------------------------
with tab_single:
    st.subheader("Enter property details")
    a, b, c = st.columns(3)
    with a:
        suburb = st.selectbox("Suburb", art["suburbs"])
        ptype = st.selectbox("Property type", art["types"])
        beds = st.number_input("Bedrooms", 1, 10, 3, 1)
    with b:
        baths = st.number_input("Bathrooms", 1, 8, 2, 1)
        cars = st.number_input("Car spaces", 0, 6, 1, 1)
    with c:
        is_unit = str(ptype).lower() == "unit"
        land = st.number_input(
            "Land size (m²)", 0, 3000,
            0 if is_unit else 500, 10,
            help="Leave at 0 for apartments — they have no land component.",
            disabled=is_unit)
        dist = st.number_input("Distance to CBD (km)", 0.0, 80.0, 20.0, 0.5)

    if st.button("Estimate sale price", type="primary", use_container_width=True):
        ui = {"suburb": suburb, "property_type": ptype, "bedrooms": beds,
              "bathrooms": baths, "car_spaces": cars,
              "land_size_sqm": np.nan if (is_unit or land == 0) else land,
              "distance_to_cbd_km": dist}
        pred = float(art["pipeline"].predict(build_row(art, ui))[0])
        mae = m["test_mae"]

        st.success(f"### Estimated sale price: ${pred:,.0f}")
        st.write(
            f"**Indicative range:** \\${max(0, pred-mae):,.0f} — \\${pred+mae:,.0f}  \n"
            f"*(± one mean absolute error; roughly a two-in-three confidence band)*")
        st.info(
            "**Interpret with care.** This estimate reflects only the seven attributes "
            "entered. It cannot see renovation quality, aspect, views, floor level, "
            "street appeal, or whether the sale was distressed — all of which move real "
            "Sydney prices materially. Treat it as a starting point for a valuation, "
            "not a substitute for one.")

# ----------------------------- batch ----------------------------------------
with tab_batch:
    st.subheader("Score many properties at once")
    st.write("Upload a CSV with columns: "
             f"`{'`, `'.join(art['ui_features'])}`")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        st.write("Preview of uploaded data:")
        st.dataframe(raw.head(), use_container_width=True)
        missing = [c for c in ["suburb", "property_type", "bedrooms", "bathrooms"]
                   if c not in raw.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            rows = [build_row(art, r._asdict() if hasattr(r, "_asdict") else dict(r))
                    for _, r in raw.iterrows()]
            preds = art["pipeline"].predict(pd.concat(rows, ignore_index=True))
            out = raw.copy()
            out["predicted_price"] = np.round(preds).astype(int)
            st.success(f"Scored {len(out)} properties.")
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions",
                               out.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")

# ----------------------------- about ----------------------------------------
with tab_about:
    st.subheader("How this model was built")
    st.markdown(f"""
**Selected model:** {art['model_name']}, chosen by 5-fold cross-validated R² from three
candidates spanning the bias–variance spectrum — Ridge Regression, Random Forest and
Gradient Boosting.

**Training data:** {art['n_train']} sold properties collected manually from public
listings across {len(art['suburbs'])} Sydney suburbs
({', '.join(art['suburbs'])}).

**Features used by the model:** {len(art['numeric']) + len(art['categorical'])} in total.
Seven are collected from the user here; the rest are either engineered from those
(total rooms, land per room, unit indicator) or filled from the training median.

**Preprocessing** — median imputation for numeric fields, most-frequent imputation and
one-hot encoding for categorical fields, standardisation for numeric fields. All of it is
fitted inside the pipeline on training folds only, so nothing leaks from the test set.

### Known limitations

- Trained on roughly {art['n_train']} properties from a small number of suburbs; it will
  not generalise to suburbs it has never seen.
- Cannot extrapolate beyond the price range in its training data — a tree-based model
  predicts a flat value outside that range.
- Blind to condition, renovation quality, aspect, views, floor level and street appeal.
- Auction results are disclosed more often than private-treaty sales, so the training
  sample is biased toward auction-suitable stock.

### Fairness note

Suburb is the strongest single predictor, which means the model encodes existing spatial
price structure — including whatever historical inequity produced it. Used to *value*
property that is defensible; used to *screen* buyers or set lending terms it would
propagate that structure. It should not be deployed for the latter.
""")
