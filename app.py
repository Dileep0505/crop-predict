
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="SMARTCROP",
    page_icon="🌱",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "saved_models"

@st.cache_resource
def load_models():
    model = joblib.load(MODEL_DIR / "crop_model.pkl")
    encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
    features = joblib.load(MODEL_DIR / "feature_columns.pkl")
    return model, encoder, features

st.markdown("""
<style>
.main {
    background-color: #f5f9f3;
}
.title {
    text-align: center;
    color: #176b3a;
    font-size: 42px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #536b59;
    font-size: 18px;
}
.result {
    background-color: #e8f5e9;
    padding: 18px;
    border-radius: 12px;
    border-left: 5px solid #2e8b57;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">🌱 SMARTCROP</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Smart Crop Recommendation System</div>',
    unsafe_allow_html=True
)

st.write("")
st.write(
    "Enter your soil nutrient values and environmental conditions "
    "to discover the three most suitable crop recommendations."
)

try:
    model, label_encoder, features = load_models()
except Exception as e:
    st.error("Machine learning model files could not be loaded.")
    st.info(
        "Check that the three model files are inside the "
        "saved_models folder."
    )
    st.stop()

st.divider()

st.subheader("🌾 Enter Soil and Environmental Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🧪 Soil Nutrients")

    N = st.number_input(
        "Nitrogen (N)",
        value=90.0,
        step=1.0
    )

    P = st.number_input(
        "Phosphorus (P)",
        value=42.0,
        step=1.0
    )

    K = st.number_input(
        "Potassium (K)",
        value=43.0,
        step=1.0
    )

    ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5,
        step=0.1
    )

with col2:
    st.markdown("### 🌦️ Environmental Conditions")

    temperature = st.number_input(
        "Temperature (°C)",
        value=25.5,
        step=0.1
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0,
        step=0.1
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        value=103.46,
        step=1.0
    )

st.divider()

soil_suitability = {
    "rice": ["Clay soil", "Clay loam", "Alluvial soil"],
    "maize": ["Well-drained loamy soil", "Sandy loam", "Silt loam"],
    "chickpea": ["Clay loam", "Loam", "Sandy loam"],
    "kidneybeans": ["Well-drained loam", "Sandy loam", "Silt loam"],
    "pigeonpeas": ["Well-drained black soil", "Sandy loam", "Clay loam"],
    "mothbeans": ["Sandy soil", "Sandy loam", "Loamy sand"],
    "mungbean": ["Well-drained loam", "Sandy loam", "Silt loam"],
    "blackgram": ["Loam", "Sandy loam", "Clay loam"],
    "lentil": ["Clay loam", "Loam", "Silt loam"],
    "pomegranate": ["Well-drained loam", "Sandy loam", "Sandy soil"],
    "banana": ["Deep loamy soil", "Alluvial soil", "Clay loam with good drainage"],
    "mango": ["Deep loam", "Sandy loam", "Alluvial soil"],
    "grapes": ["Well-drained sandy loam", "Loam", "Gravelly loam"],
    "watermelon": ["Sandy loam", "Loamy sand", "Well-drained alluvial soil"],
    "muskmelon": ["Sandy loam", "Loamy sand", "Alluvial loam"],
    "apple": ["Well-drained loam", "Sandy loam", "Silt loam"],
    "orange": ["Deep well-drained loam", "Sandy loam", "Alluvial loam"],
    "papaya": ["Well-drained loam", "Sandy loam", "Alluvial soil"],
    "coconut": ["Sandy loam", "Alluvial soil", "Lateritic soil"],
    "cotton": ["Black cotton soil", "Alluvial loam", "Well-drained clay loam"],
    "jute": ["Alluvial soil", "Loam", "Clay loam"],
    "coffee": ["Deep, well-drained loamy soil", "Lateritic soil", "Clay loam with good drainage"]
}

fertilizer_guidance = {
    "Nitrogen (N)": ["Urea"],
    "Phosphorus (P)": ["DAP", "SSP"],
    "Potassium (K)": ["MOP"]
}

if st.button("🌱 Recommend Crops", type="primary", use_container_width=True):

    input_data = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=features
    )

    probabilities = model.predict_proba(input_data)[0]

    top3_indices = np.argsort(probabilities)[-3:][::-1]

    top3_crops = label_encoder.inverse_transform(top3_indices)

    st.success("Crop recommendations generated successfully!")

    st.subheader("🏆 Top 3 Recommended Crops")

    for rank, crop in enumerate(top3_crops, start=1):

        crop_name = crop.lower().strip()

        probability = probabilities[top3_indices[rank - 1]] * 100

        soils = soil_suitability.get(
            crop_name,
            [
                "Soil suitability reference not available",
                "Consult a local agricultural officer",
                "Confirm through soil assessment"
            ]
        )

        with st.container(border=True):
            st.markdown(
                f"### {rank}. 🌿 {crop.capitalize()}"
            )

            st.progress(float(probability / 100))

            st.write(
                f"Model probability: **{probability:.2f}%**"
            )

            st.markdown("**Suitable soil types:**")

            for soil in soils:
                st.write(f"• {soil}")

    st.divider()

    st.subheader("🧪 General NPK Fertilizer Guidance")

    for nutrient, fertilizers in fertilizer_guidance.items():
        st.write(
            f"**{nutrient}:** {', '.join(fertilizers)}"
        )

    st.warning(
        "These are general fertilizer-source recommendations, "
        "not application doses. Actual fertilizer requirements "
        "depend on soil-test results, crop variety, growth stage, "
        "soil conditions and expected yield."
    )

    st.info(
        "Soil types shown are general suitability references. "
        "They do not identify the actual soil in your field."
    )

st.divider()

st.caption(
    "SMARTCROP | Machine Learning Based Crop Recommendation System"
)
