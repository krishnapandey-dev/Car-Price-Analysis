# streamlit_app.py
import os
import joblib
import pandas as pd
import streamlit as st

# -----------------------------
# Config
# -----------------------------
MODEL_PATH = os.getenv("MODEL_PATH", "random_forest_regressor_model.pkl")
DATA_PATH = os.getenv("DATA_PATH", "CAR DETAILS FROM CAR DEKHO.csv")

# Training-time categorical feature names (as in CSV)
CATEGORICAL_COLS = ["fuel", "seller_type", "transmission", "owner"]

# Common alias map seen in various notebooks/UI fields
ALIAS_MAP = {
    "sellertype": "seller_type",
    "kmdriven": "km_driven",
    "sellingprice": "selling_price",
    "fueltype": "fuel",
}

# -----------------------------
# Helpers
# -----------------------------
def standardize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def harmonize_aliases(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for old, new in ALIAS_MAP.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    return df

@st.cache_data(show_spinner=False)
def load_expected_columns(data_path: str) -> pd.Index:
    """
    Rebuild exact training feature columns by applying the same preprocessing
    to the original training CSV used in the notebook.
    """
    path = data_path
    if not os.path.exists(path):
        alt = os.path.join("content", "CAR DETAILS FROM CAR DEKHO.csv")
        if os.path.exists(alt):
            path = alt
        else:
            raise FileNotFoundError(
                f"Training CSV not found. Set DATA_PATH or place the file at:\n- {data_path}\n- {alt}"
            )

    df = pd.read_csv(path)
    df = standardize_cols(df)
    df = harmonize_aliases(df)

    # Drop high-cardinality feature and label used in training
    for col in ["name", "selling_price"]:
        if col in df.columns:
            df = df.drop(col, axis=1)

    # One-hot encode with drop_first=True (exact training behavior)
    cols_for_dummies = [c for c in CATEGORICAL_COLS if c in df.columns]
    if len(cols_for_dummies) != len(CATEGORICAL_COLS):
        missing = sorted(set(CATEGORICAL_COLS) - set(cols_for_dummies))
        raise KeyError(f"Missing categorical columns in CSV: {missing}. Check your CSV headers.")

    df_enc = pd.get_dummies(df, columns=cols_for_dummies, drop_first=True)
    return df_enc.columns

def preprocess_input(payload: dict, expected_columns: pd.Index) -> pd.DataFrame:
    """
    Training-aligned preprocessing:
    - standardize names
    - alias-map to CSV names
    - drop 'name' and 'selling_price' if present
    - one-hot encode on CATEGORICAL_COLS with drop_first=True
    - reindex to expected_columns
    """
    X = pd.DataFrame([payload]).copy()
    X = standardize_cols(X)
    X = harmonize_aliases(X)

    # Drop unused/high-cardinality and label if included
    for col in ["name", "selling_price"]:
        if col in X.columns:
            X = X.drop(col, axis=1)

    # Ensure numeric
    for num in ["year", "km_driven"]:
        if num in X.columns:
            X[num] = pd.to_numeric(X[num], errors="coerce")

    # One-hot encode like training
    cols_for_dummies = [c for c in CATEGORICAL_COLS if c in X.columns]
    X_enc = pd.get_dummies(X, columns=cols_for_dummies, drop_first=True)

    # Align to expected training columns
    X_proc = X_enc.reindex(columns=expected_columns, fill_value=0)

    # Optional: cast uint8 dummies to bool for consistency
    for col in X_proc.columns:
        if str(X_proc[col].dtype) == "uint8":
            X_proc[col] = X_proc[col].astype(bool)

    return X_proc

@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    return joblib.load(model_path)

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Car Resale Price Prediction", page_icon="🚗", layout="centered")
st.title("Car Resale Price Prediction")

with st.sidebar:
    st.header("Model & Data")
    st.caption("Set paths here if they differ from defaults.")
    model_path_in = st.text_input("Model path", value=MODEL_PATH)
    data_path_in = st.text_input("Training CSV path", value=DATA_PATH)
    refresh_cols = st.button("Reload training columns")

# Live config from sidebar
MODEL_PATH = model_path_in or MODEL_PATH
DATA_PATH = data_path_in or DATA_PATH

# Load resources
try:
    if refresh_cols:
        load_expected_columns.clear()
    expected_columns = load_expected_columns(DATA_PATH)
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Startup error: {e}")
    st.stop()

st.subheader("Enter car details")

col1, col2 = st.columns(2)
with col1:
    year = st.number_input("Year", min_value=1980, max_value=2035, value=2014, step=1)
    km_driven = st.number_input("Km driven", min_value=0, max_value=1_000_000, value=60000, step=100)
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
with col2:
    fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
    seller_type = st.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
    owner = st.selectbox(
        "Owner",
        ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]
    )

if st.button("Predict price", type="primary"):
    try:
        # Use canonical training names; alias mapping will still accept UI variants
        payload = {
            "year": year,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
        }
        X = preprocess_input(payload, expected_columns)
        pred = float(model.predict(X)[0])

        st.success(f"Predicted selling price: ₹ {pred:,.0f}")
        with st.expander("Show model input (after preprocessing)"):
            st.dataframe(X)
        with st.expander("Expected training columns"):
            st.write(list(expected_columns))
    except Exception as e:
        st.error(f"Prediction error: {e}")
