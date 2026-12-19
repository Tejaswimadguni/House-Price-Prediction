from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Estimator", layout="centered")

# Plain black-and-white styling
st.markdown(
    """
    <style>
        #MainMenu, header, footer { visibility: hidden; }
        .block-container {
            max-width: 720px;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
        }
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
            color: #111111;
        }
        .page-title {
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }
        .page-sub {
            font-size: 0.95rem;
            color: #555555;
            padding-bottom: 1.25rem;
            border-bottom: 1px solid #111111;
            margin-bottom: 1.5rem;
        }
        [data-testid="stForm"] {
            border: 1px solid #d9d9d9;
            border-radius: 2px;
            padding: 1.25rem 1.5rem;
            background: #ffffff;
        }
        [data-testid="stFormSubmitButton"] button {
            background-color: #111111;
            border: 1px solid #111111;
            border-radius: 2px;
            padding: 0.6rem 1rem;
        }
        [data-testid="stFormSubmitButton"] button p {
            color: #ffffff;
            font-weight: 600;
            margin: 0;
        }
        [data-testid="stFormSubmitButton"] button:hover {
            background-color: #2f2f2f;
            border-color: #2f2f2f;
        }
        .result-box {
            margin-top: 1.5rem;
            border: 1px solid #111111;
            border-radius: 2px;
            padding: 1.5rem;
            background: #fafafa;
        }
        .result-label {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #555555;
            margin-bottom: 0.35rem;
        }
        .result-price {
            font-size: 2.3rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            line-height: 1.1;
        }
        .result-note {
            margin-top: 0.6rem;
            font-size: 0.85rem;
            color: #555555;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Relative path: app/app.py -> project root -> models/house_price_lasso.joblib
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "house_price_lasso.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


artifact = load_model()
pipe = artifact["pipeline"]
feature_columns = artifact["feature_columns"]
scaler = pipe.named_steps["scaler"]

neighborhoods = sorted(
    col.replace("Neighborhood_", "")
    for col in feature_columns
    if col.startswith("Neighborhood_")
)

st.markdown('<div class="page-title">House Price Estimator</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Enter the main details of a house to estimate its sale price. '
    'Other fields stay at training averages.</div>',
    unsafe_allow_html=True,
)

with st.form("house_form"):
    col1, col2 = st.columns(2)

    with col1:
        gr_liv_area = st.number_input("Living area (sq ft)", min_value=300, max_value=4500, value=1500, step=50)
        total_bsmt_sf = st.number_input("Basement area (sq ft)", min_value=0, max_value=4000, value=900, step=50)
        lot_area = st.number_input("Lot size (sq ft)", min_value=1000, max_value=100000, value=9500, step=500)
        year_built = st.number_input("Year built", min_value=1870, max_value=2026, value=1995, step=1)

    with col2:
        bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=3, step=1)
        full_bath = st.number_input("Full bathrooms", min_value=0, max_value=5, value=2, step=1)
        garage_cars = st.number_input("Garage capacity (cars)", min_value=0, max_value=5, value=2, step=1)
        year_remod = st.number_input("Year remodeled", min_value=1950, max_value=2026, value=2000, step=1)

    scol1, scol2 = st.columns(2)
    with scol1:
        overall_qual = st.slider("Overall quality (1-10)", min_value=1, max_value=10, value=6)
    with scol2:
        overall_cond = st.slider("Overall condition (1-10)", min_value=1, max_value=10, value=5)

    if neighborhoods:
        neighborhood = st.selectbox("Neighborhood", ["Average (don't specify)"] + neighborhoods)
    else:
        neighborhood = None

    submitted = st.form_submit_button("Estimate price", type="primary", width="stretch")

if submitted:
    row = pd.DataFrame([scaler.mean_], columns=feature_columns)

    inputs = {
        "GrLivArea": gr_liv_area,
        "TotalBsmtSF": total_bsmt_sf,
        "LotArea": lot_area,
        "YearBuilt": year_built,
        "YearRemodAdd": year_remod,
        "OverallQual": overall_qual,
        "OverallCond": overall_cond,
        "BedroomAbvGr": bedrooms,
        "FullBath": full_bath,
        "GarageCars": garage_cars,
    }

    for col, val in inputs.items():
        if col in row.columns:
            row.at[0, col] = float(val)

    if neighborhood and neighborhood != "Average (don't specify)":
        for col in feature_columns:
            if col.startswith("Neighborhood_"):
                row.at[0, col] = 0.0
        target_col = f"Neighborhood_{neighborhood}"
        if target_col in row.columns:
            row.at[0, target_col] = 1.0

    price = max(0.0, float(pipe.predict(row)[0]))

    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-label">Estimated sale price</div>
            <div class="result-price">${price:,.0f}</div>
            <div class="result-note">Held-out test MAE: ~$16,700 (trained on 2006–2010 Ames, Iowa sales)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )