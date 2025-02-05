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
