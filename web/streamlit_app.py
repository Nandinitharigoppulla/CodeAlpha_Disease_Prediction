# web/streamlit_app.py
import streamlit as st
import requests


# ------------------------------
# Page configuration
# ------------------------------
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="auto"
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton > button {
        background-color: #dc3545;
        color: white;
        font-weight: bold;
        border-radius: 12px;
        padding: 0.5rem 2rem;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #c82333;
        color: white;
    }
    .prediction-box {
        background-color: #e9ecef;
        padding: 20px;
        border-radius: 15px;
        margin-top: 20px;
        text-align: center;
    }
    .risk-high {
        color: #dc3545;
        font-weight: bold;
        font-size: 24px;
    }
    .risk-low {
        color: #28a745;
        font-weight: bold;
        font-size: 24px;
    }
    .info-text {
        font-size: 14px;
        color: #6c757d;
    }
</style>
""", unsafe_allow_html=True)

st.title("❤️ Heart Disease Risk Assessment Tool")
st.markdown("*Enter your clinical parameters below to get an instant prediction*")
st.markdown("---")

# ------------------------------
# Input form layout (two columns)
# ------------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=20, max_value=100, value=55, step=1)
    sex = st.selectbox("Sex", options=["Male", "Female"])
    cp = st.selectbox("Chest Pain Type", 
                      options=["typical angina", "atypical angina", "non-anginal", "asymptomatic"])
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=120, step=5)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200, step=10)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[False, True])

with col2:
    restecg = st.selectbox("Resting ECG", 
                           options=["normal", "st-t abnormality", "lv hypertrophy"])
    thalch = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150, step=5)
    exang = st.selectbox("Exercise Induced Angina", options=[False, True])
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1, format="%.1f")
    slope = st.selectbox("Slope of ST Segment", options=["upsloping", "flat", "downsloping"])
    ca = st.number_input("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0, step=1)
    thal = st.selectbox("Thalassemia", options=["normal", "fixed defect", "reversable defect"])

# ------------------------------
# Prediction button and API call
# ------------------------------
api_url = st.text_input("FastAPI Endpoint URL", value="http://localhost:8000/predict", help="Make sure FastAPI is running")

if st.button("🔍 Predict Heart Disease Risk"):
    # Prepare payload
    payload = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalch": thalch,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }
    
    try:
        response = requests.post(api_url, json=payload, timeout=10)
        if response.status_code == 200:
            result = response.json()
            prediction = result["prediction"]
            prob = result["probability"] * 100
            message = result["message"]
            
            st.markdown("---")
            st.subheader("📊 Prediction Result")
            colA, colB = st.columns(2)
            with colA:
                if prediction == 1:
                    st.markdown('<div class="prediction-box"><span class="risk-high">⚠️ Positive</span><br>High Risk</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="prediction-box"><span class="risk-low">✅ Negative</span><br>Low Risk</div>', unsafe_allow_html=True)
            with colB:
                st.metric("Confidence (Probability)", f"{prob:.1f}%")
            st.info(f"**Clinical Interpretation:** {message}")
            
            # Explanation
            with st.expander("📖 Understanding your result"):
                st.write("""
                - **Positive**: Indicates likelihood of heart disease. Consult a cardiologist.
                - **Negative**: Low probability, but lifestyle factors still matter.
                - The model uses 13 clinical features and was trained on the UCI Heart Disease dataset.
                - This tool is for informational purposes only, not a substitute for professional medical advice.
                """)
        else:
            st.error(f"API error {response.status_code}: {response.text}")
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to FastAPI. Please start the API server first (run `python api/app.py`).")
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")

st.markdown("---")
st.markdown('<p class="info-text">© 2025 Heart Disease Prediction | Machine Learning Model with 85%+ Accuracy</p>', unsafe_allow_html=True)