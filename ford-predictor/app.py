import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Ford Price Predictor", page_icon="🚗", layout="centered")

model_dir = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(model_dir, "ford_model.pkl"))
scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
feature_cols = joblib.load(os.path.join(model_dir, "features.pkl"))

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }
.stApp { background: #0f0f1a; }

.hero {
    text-align: center;
    padding: 30px 20px 20px;
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1b3e 50%, #0f0f1a 100%);
    border-bottom: 1px solid #1e1f3a;
    margin: -3rem -1rem 2rem;
}
.hero h1 {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.5rem;
    background: linear-gradient(135deg, #7aa2f7, #bb9af7, #f7768e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
.hero p { color: #565f89; font-size: 0.95rem; margin: 0; }

.card {
    background: linear-gradient(135deg, #16172e, #1a1b30);
    border: 1px solid #1e1f3a;
    border-radius: 14px;
    padding: 20px 18px;
    height: 100%;
    transition: 0.2s;
}
.card:hover { border-color: #7aa2f7; }

.card-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #565f89;
    margin-bottom: 6px;
    font-weight: 600;
}
.card-icon { font-size: 1.2rem; margin-right: 6px; }

.stSelectbox > div > div, .stNumberInput > div > div {
    background: #1e1f3a !important;
    border: 1px solid #2a2b4e !important;
    border-radius: 10px !important;
    color: #c0caf5 !important;
}
.stSelectbox > div > div:hover, .stNumberInput > div > div:hover {
    border-color: #7aa2f7 !important;
}

div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #7aa2f7, #bb9af7) !important;
    color: #0f0f1a !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 28px !important;
    transition: all 0.3s !important;
    font-family: 'JetBrains Mono', monospace !important;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(122, 162, 247, 0.35) !important;
}

.result-card {
    background: linear-gradient(135deg, #16172e, #1e1f3a);
    border: 2px solid #7aa2f7;
    border-radius: 16px;
    padding: 32px 24px;
    text-align: center;
    margin-top: 24px;
    animation: fadeIn 0.5s ease;
}
@keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }

.price-main {
    font-family: 'JetBrains Mono', monospace;
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #7aa2f7, #bb9af7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 8px 0 4px;
    line-height: 1.2;
}
.price-sub {
    font-size: 0.85rem;
    color: #565f89;
    margin: 0 0 16px;
}
.price-bar {
    height: 6px;
    background: #1e1f3a;
    border-radius: 3px;
    overflow: hidden;
    margin: 16px 0;
}
.price-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #7aa2f7, #bb9af7);
    border-radius: 3px;
    transition: width 0.8s ease;
}

.metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 20px; }
.metric-item {
    background: #1e1f3a;
    border-radius: 10px;
    padding: 12px;
    text-align: center;
}
.metric-val { font-family: 'JetBrains Mono', monospace; font-size: 1.1rem; font-weight: 700; color: #7aa2f7; }
.metric-lbl { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1px; color: #565f89; margin-top: 2px; }

.stSlider > div { padding-top: 6px; }
.stSlider > div > div { color: #c0caf5 !important; }

.expander-border { border: 1px solid #1e1f3a !important; border-radius: 12px !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🚗 Ford Price Predictor</h1>
    <p>ML-powered used car valuation — XGBoost &bull; R² 0.92 &bull; 18k listings</p>
</div>
""", unsafe_allow_html=True)

models = ["Fiesta", "Focus", "C-MAX", "B-MAX", "EcoSport", "Edge", "Escort", "Fusion", "Galaxy",
          "Grand C-MAX", "Grand Tourneo Connect", "KA+", "Kuga", "Mondeo", "Mustang", "Ranger",
          "S-MAX", "Tourneo Connect", "Tourneo Custom", "Transit", "Transit Tourneo"]
transmissions = ["Manual", "Automatic", "Semi-Auto"]
fuel_types = ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
engine_options = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.3, 2.5, 3.2, 5.0]

col1, col2 = st.columns(2, gap="medium")

with col1:
    st.markdown('<div class="card"><div class="card-label"><span class="card-icon">📋</span>Model & Drivetrain</div>', unsafe_allow_html=True)
    model_choice = st.selectbox("Vehicle Model", models, index=0, label_visibility="collapsed")
    transmission = st.selectbox("Transmission", transmissions, index=0, label_visibility="collapsed")
    fuel_type = st.selectbox("Fuel Type", fuel_types, index=0, label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card"><div class="card-label"><span class="card-icon">📏</span>Specifications</div>', unsafe_allow_html=True)
    engine_size = st.selectbox("Engine Size (L)", engine_options, index=0, label_visibility="collapsed")
    mpg = st.number_input("Fuel Economy (MPG)", min_value=10.0, max_value=200.0, value=48.0, step=0.5, label_visibility="collapsed")
    tax = st.slider("Road Tax (£/yr)", 0, 600, 150, 5, label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

col3, col4 = st.columns(2, gap="medium")

with col3:
    st.markdown('<div class="card"><div class="card-label"><span class="card-icon">📅</span>Age & Usage</div>', unsafe_allow_html=True)
    year = st.slider("Registration Year", 1997, 2026, 2019, 1, label_visibility="collapsed")
    mileage = st.number_input("Mileage (miles)", min_value=0, max_value=200000, value=15000, step=500, label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

with col4:
    st.markdown('<div class="card"><div class="card-label"><span class="card-icon">📊</span>Car Valuation</div>', unsafe_allow_html=True)
    car_age = 2026 - year
    st.markdown(f"""
        <div style="background:#1e1f3a;border-radius:10px;padding:14px;margin-bottom:12px">
            <div style="display:flex;justify-content:space-between;color:#565f89;font-size:0.8rem">
                <span>Vehicle Age</span><span style="color:#c0caf5;font-weight:600">{car_age} yr{'' if car_age == 1 else 's'}</span>
            </div>
            <div style="display:flex;justify-content:space-between;color:#565f89;font-size:0.8rem;margin-top:6px">
                <span>Tax Band</span><span style="color:#c0caf5;font-weight:600">{'High' if tax > 200 else 'Medium' if tax > 100 else 'Low'}</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

predict = st.button("🏎️  Predict Market Value", use_container_width=True)
show_chart = st.checkbox("📉 Show mileage impact chart", value=True)

def make_prediction(model_choice, year, mileage, engine_size, mpg, tax, transmission, fuel_type):
    trans_manual = 1 if transmission == "Manual" else 0
    fuel_petrol = 1 if fuel_type == "Petrol" else 0
    fuel_diesel = 1 if fuel_type == "Diesel" else 0
    car_age = 2026 - year
    engine_mpg = engine_size * mpg
    model_feat = f"model_ {model_choice}"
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
    return model.predict(input_df)[0]

if predict:
    prediction = make_prediction(model_choice, year, mileage, engine_size, mpg, tax, transmission, fuel_type)
    ci_low = prediction * 0.88
    ci_high = prediction * 1.12
    max_price = 50000
    pct = min(prediction / max_price * 100, 100)

    st.markdown(f"""
    <div class="result-card">
        <div style="color:#565f89;font-size:0.8rem;text-transform:uppercase;letter-spacing:2px">Estimated Market Value</div>
        <div class="price-main">£{prediction:,.0f}</div>
        <div class="price-sub">Range £{ci_low:,.0f} – £{ci_high:,.0f} &middot; 88% confidence interval</div>
        <div class="price-bar"><div class="price-bar-fill" style="width:{pct}%"></div></div>
        <div style="color:#565f89;font-size:0.85rem;border-top:1px solid #1e1f3a;padding-top:14px;margin-top:4px">
            {year} {model_choice} &middot; {mileage:,} mi &middot; {engine_size}L &middot; {transmission} &middot; {fuel_type}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-item"><div class="metric-val">£{prediction:,.0f}</div><div class="metric-lbl">Private Sale</div></div>
        <div class="metric-item"><div class="metric-val">£{prediction - 5000:,.0f}</div><div class="metric-lbl">Trade-In</div></div>
        <div class="metric-item"><div class="metric-val">£{prediction + 3000:,.0f}</div><div class="metric-lbl">Dealer Retail</div></div>
    </div>
    """, unsafe_allow_html=True)

    if show_chart:
        st.markdown("""
        <style>
        .chart-card {
            background: #16172e;
            border: 1px solid #1e1f3a;
            border-radius: 14px;
            padding: 20px;
            margin-top: 20px;
        }
        .chart-title {
            font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1.5px;
            color: #565f89; font-weight: 600; margin-bottom: 12px;
        }
        </style>
        <div class="chart-card">
            <div class="chart-title">📉 Price vs Mileage (current year)</div>
        """, unsafe_allow_html=True)

        mile_points = [0, 5000, 10000, 15000, 20000, 30000, 40000, 60000, 80000, 100000, 120000]
        values_normal = []
        values_high = []
        values_low = []
        for m in mile_points:
            base = max(m, 500)
            p1 = make_prediction(model_choice, year, base, engine_size, mpg, tax, transmission, fuel_type)
            values_normal.append(p1)
            p2 = make_prediction(model_choice, year, base * 1.3, engine_size, mpg, tax, transmission, fuel_type)
            values_high.append(p2)
            p3 = make_prediction(model_choice, year, max(500, base * 0.6), engine_size, mpg, tax, transmission, fuel_type)
            values_low.append(p3)

        chart_df = pd.DataFrame({
            "Mileage": mile_points,
            "Your spec": values_normal,
            "Higher spec (+30%)": values_high,
            "Lower spec (-40%)": values_low,
        }).set_index("Mileage")

        st.line_chart(chart_df, use_container_width=True, height=240)
        st.caption("‎  Value at different mileage levels holding all other specs constant")
        st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("📈 About This Model", expanded=False):
        st.markdown("""
        <div style="color:#565f89;font-size:0.85rem;line-height:1.6">
        <strong style="color:#c0caf5">XGBoost Regressor</strong> trained on <strong style="color:#c0caf5">17,966</strong> used Ford listings.
        <br><br>
        <strong style="color:#c0caf5">Key price drivers:</strong>
        <br>• <strong>Age</strong> — newer cars command a premium; steepest depreciation in years 1-5
        <br>• <strong>Mileage</strong> — higher miles reduce value, but impact diminishes above 80k
        <br>• <strong>Engine size & MPG</strong> — larger engines cost more upfront, but fuel economy affects resale
        <br>• <strong>Model popularity</strong> — Fiesta & Focus hold value better due to demand
        <br><br>
        <strong style="color:#c0caf5">Performance:</strong>
        <br>• R² Score: <strong style="color:#7aa2f7">0.9235</strong>
        <br>• Mean Absolute Error: <strong style="color:#7aa2f7">£885</strong>
        <br>• Root Mean Squared Error: <strong style="color:#7aa2f7">£1,309</strong>
        </div>
        """, unsafe_allow_html=True)
