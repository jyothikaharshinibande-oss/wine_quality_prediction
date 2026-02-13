import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="🍷 Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

# -----------------------------
# Load model and scaler
# -----------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("finalized_RFmodel.sav", "rb"))
    scaler = pickle.load(open("scaler_model.csv", "rb"))
    return model, scaler

model, scaler = load_model()

# -----------------------------
# Title & description
# -----------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: #800000;'>🍷 Wine Quality Prediction App</h1>
    <p style='text-align: center; font-size:18px;'>
    Predict the quality of red wine using Machine Learning 🍇
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# Sidebar inputs
# -----------------------------
st.sidebar.header("🔧 Input Wine Features")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 4.0, 16.0, 7.4)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 1.6, 0.7)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.0)
residual_sugar = st.sidebar.slider("Residual Sugar (log)", 0.1, 2.0, 0.65)
chlorides = st.sidebar.slider("Chlorides (log)", -4.0, 0.0, -1.0)
free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 1.0, 72.0, 14.0)
total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide (log)", 1.0, 6.0, 4.5)
density = st.sidebar.slider("Density", 0.9900, 1.0040, 0.9978)
pH = st.sidebar.slider("pH", 2.5, 4.5, 3.5)
sulphates = st.sidebar.slider("Sulphates (log)", -2.0, 2.0, 0.5)
alcohol = st.sidebar.slider("Alcohol", 8.0, 15.0, 10.0)

# -----------------------------
# Create input dataframe
# -----------------------------
feature_names = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
    'pH', 'sulphates', 'alcohol'
]

input_data = pd.DataFrame([[
    fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
    chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
    pH, sulphates, alcohol
]], columns=feature_names)

# -----------------------------
# Main layout
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Input Features")
    st.dataframe(input_data, use_container_width=True)

with col2:
    st.subheader("🎯 Prediction Result")

    if st.button("🍷 Predict Wine Quality", use_container_width=True):
        # Scale input
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)
        predicted_quality = int(round(prediction[0]))

        # Quality label
        if predicted_quality <= 4:
            quality_label = "❌ Poor"
            color = "red"
        elif predicted_quality <= 6:
            quality_label = "⚠️ Average"
            color = "orange"
        else:
            quality_label = "✅ Good"
            color = "green"

        st.markdown(
            f"""
            <div style='
                background-color:#f9f9f9;
                padding:25px;
                border-radius:12px;
                text-align:center;
                box-shadow:0px 4px 10px rgba(0,0,0,0.1);
            '>
                <h2 style='color:{color};'>Predicted Quality: {predicted_quality}</h2>
                <h3>{quality_label}</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------
# Footer
# -----------------------------
st.divider()
st.markdown(
    "<p style='text-align:center;'>Made with ❤️ using Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)
