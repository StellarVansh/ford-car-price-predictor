import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Ford Car Price Predictor", page_icon="🚗", layout="centered")

model_dir = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(model_dir, "ford_model.pkl"))
scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
feature_cols = joblib.load(os.path.join(model_dir, "features.pkl"))

st.markdown("""
<style>
    .main { background-color: #0a0a1a; }
    .stApp { background-color: #0a0a1a; }
    h1, h2, h3, h4, label, p { color: #c0caf5 !important; font-family: 'JetBrains Mono', monospace; }
    .stButton > button {
        background: linear-gradient(135deg, #7aa2f7, #bb9af7);
        color: #0a0a1a;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-size: 16px;
        transition: 0.3s;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(122, 162, 247, 0.4);
    }
    .stSelectbox, .stNumberInput { background-color: #1a1b2e; border-radius: 8px; }
    .stSelectbox > div, .stNumberInput > div { background-color: #1a1b2e; border: 1px solid #3b4261; border-radius: 8px; color: #c0caf5; }
    .prediction-box {
        background: linear-gradient(135deg, #1a1b2e, #2a2b4e);
        border: 2px solid #7aa2f7;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        margin-top: 20px;
    }
    .price-value { font-size: 42px; font-weight: bold; color: #7aa2f7; margin: 10px 0; }
    .metric-box {
        background: #1a1b2e;
        border: 1px solid #3b4261;
        border-radius: 12px;
        padding: 15px;
        text-align: center;
    }
    .st-emotion-cache-16txtl3 { padding: 2rem 1rem; }
</style>
""", unsafe_allow_html=True)

st.title("🚗 Ford Car Price Predictor")
st.markdown("Predict the market price of a used Ford car using ML (XGBoost R² = 0.92)")

models = ["Fiesta", "Focus", "C-MAX", "B-MAX", "EcoSport", "Edge", "Escort", "Fusion", "Galaxy",
          "Grand C-MAX", "Grand Tourneo Connect", "KA+", "Kuga", "Mondeo", "Mustang", "Ranger",
          "S-MAX", "Tourneo Connect", "Tourneo Custom", "Transit", "Transit Tourneo"]

transmissions = ["Manual", "Automatic", "Semi-Auto"]
fuel_types = ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]

with st.container():
    col1, col2, col3 = st.columns(3)
    with col1:
        model_choice = st.selectbox("Model", models, index=0)
        year = st.number_input("Year", min_value=1990, max_value=2026, value=2019, step=1)
        transmission = st.selectbox("Transmission", transmissions, index=0)
    with col2:
        mileage = st.number_input("Mileage (miles)", min_value=0, max_value=200000, value=15000, step=100)
        engine_size = st.selectbox("Engine Size (L)", [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.3, 2.5, 3.2, 5.0], index=0)
        fuel_type = st.selectbox("Fuel Type", fuel_types, index=0)
    with col3:
        mpg = st.number_input("MPG", min_value=10.0, max_value=200.0, value=50.0, step=0.1)
        tax = st.number_input("Tax (£)", min_value=0, max_value=600, value=145, step=5)

if st.button("🏎️ Predict Price"):
    model_feat = f"model_ {model_choice}"
    trans_manual = 1 if transmission == "Manual" else 0
    trans_auto = 1 if transmission == "Automatic" else 0
    fuel_petrol = 1 if fuel_type == "Petrol" else 0
    fuel_diesel = 1 if fuel_type == "Diesel" else 0

    car_age = 2026 - year
    engine_mpg = engine_size * mpg

    input_data = {
        "year": year, "mileage": mileage, "engineSize": engine_size, "mpg": mpg, "tax": tax,
        "model_ Fiesta": 1 if model_feat == "model_ Fiesta" else 0,
        "transmission_Manual": trans_manual,
        "fuelType_Petrol": fuel_petrol,
        "fuelType_Diesel": fuel_diesel,
        "car_age": car_age,
        "engine_mpg": engine_mpg,
    }

    input_df = pd.DataFrame([input_data])
    for col in feature_cols:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[feature_cols]

    cols_to_scale = ["year", "mileage", "engineSize", "mpg", "tax", "car_age", "engine_mpg"]
    input_df[cols_to_scale] = scaler.transform(input_df[cols_to_scale])

    prediction = model.predict(input_df)[0]

    st.markdown(f"""
    <div class="prediction-box">
        <p style="color: #a9b1d6; font-size: 16px; margin: 0;">Predicted Market Price</p>
        <div class="price-value">£{prediction:,.0f}</div>
        <p style="color: #565f89; font-size: 12px; margin: 0;">Based on {model_choice} ({year}) · {mileage:,} miles · {engine_size}L · {fuel_type}</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📊 Model Performance"):
        col1, col2, col3 = st.columns(3)
        col1.metric("R² Score", "0.9235")
        col2.metric("MAE", "£885")
        col3.metric("RMSE", "£1,309")
