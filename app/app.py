import streamlit as st
from pathlib import Path
import pandas as pd
import joblib

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")

# -------------------------------
# Load Model
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.pkl"

pipeline = joblib.load(MODEL_PATH)

st.success("✅ Model Loaded Successfully!")

# -------------------------------
# Sidebar
# -------------------------------

st.sidebar.header("Customer Information")

gender = st.sidebar.selectbox(
    "Gender",
    ["Male", "Female"]
)

SeniorCitizen = st.sidebar.selectbox(
    "Senior Citizen",
    [0, 1]
)

Partner = st.sidebar.selectbox(
    "Partner",
    ["Yes", "No"]
)

Dependents = st.sidebar.selectbox(
    "Dependents",
    ["Yes", "No"]
)

tenure = st.sidebar.slider(
    "Tenure (Months)",
    0,
    72,
    12
)

MonthlyCharges = st.sidebar.number_input(
    "Monthly Charges",
    value=70.0
)

TotalCharges = st.sidebar.number_input(
    "Total Charges",
    value=850.0
)
PhoneService = st.sidebar.selectbox(
    "Phone Service",
    ["Yes", "No"]
)

MultipleLines = st.sidebar.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

InternetService = st.sidebar.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

OnlineSecurity = st.sidebar.selectbox(
    "Online Security",
    ["No", "Yes", "No internet service"]
)

OnlineBackup = st.sidebar.selectbox(
    "Online Backup",
    ["No", "Yes", "No internet service"]
)

DeviceProtection = st.sidebar.selectbox(
    "Device Protection",
    ["No", "Yes", "No internet service"]
)

TechSupport = st.sidebar.selectbox(
    "Tech Support",
    ["No", "Yes", "No internet service"]
)

StreamingTV = st.sidebar.selectbox(
    "Streaming TV",
    ["No", "Yes", "No internet service"]
)

StreamingMovies = st.sidebar.selectbox(
    "Streaming Movies",
    ["No", "Yes", "No internet service"]
)

Contract = st.sidebar.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

PaperlessBilling = st.sidebar.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

PaymentMethod = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)
input_df = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [SeniorCitizen],
    "Partner": [Partner],
    "Dependents": [Dependents],
    "tenure": [tenure],
    "PhoneService": [PhoneService],
    "MultipleLines": [MultipleLines],
    "InternetService": [InternetService],
    "OnlineSecurity": [OnlineSecurity],
    "OnlineBackup": [OnlineBackup],
    "DeviceProtection": [DeviceProtection],
    "TechSupport": [TechSupport],
    "StreamingTV": [StreamingTV],
    "StreamingMovies": [StreamingMovies],
    "Contract": [Contract],
    "PaperlessBilling": [PaperlessBilling],
    "PaymentMethod": [PaymentMethod],
    "MonthlyCharges": [MonthlyCharges],
    "TotalCharges": [TotalCharges]
})
with st.expander("📋 View Customer Details"):

    st.dataframe(input_df, width="stretch")

col1, col2 = st.columns(2)

with col1:
    st.write(f"**Gender:** {gender}")
    st.write(f"**Senior Citizen:** {'Yes' if SeniorCitizen == 1 else 'No'}")
    st.write(f"**Partner:** {Partner}")
    st.write(f"**Dependents:** {Dependents}")
    st.write(f"**Tenure:** {tenure} months")

with col2:
    st.write(f"**Internet Service:** {InternetService}")
    st.write(f"**Contract:** {Contract}")
    st.write(f"**Monthly Charges:** ${MonthlyCharges:.2f}")
    st.write(f"**Total Charges:** ${TotalCharges:.2f}")
st.divider()

st.subheader("📊 Customer Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Tenure", f"{tenure} Months")

with col2:
    st.metric("Monthly Bill", f"${MonthlyCharges:.2f}")

with col3:
    st.metric("Total Charges", f"${TotalCharges:.2f}")
   

if st.button("🔍 Predict Churn"):

    # Make Prediction
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    confidence = max(probability, 1 - probability)

    st.divider()

    st.subheader("📈 Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk: This customer is likely to churn.")
    else:
        st.success("✅ Low Risk: This customer is likely to stay.")

    st.metric(
        label="Churn Probability",
        value=f"{probability:.2%}"
    )

    st.metric(
        label="Prediction Confidence",
        value=f"{confidence:.2%}"
    )

    st.write("### Risk Meter")
    st.progress(probability)

    if probability < 0.30:
        st.success("🟢 Risk Level: Low")
    elif probability < 0.70:
        st.warning("🟡 Risk Level: Medium")
    else:
        st.error("🔴 Risk Level: High")

st.divider()

st.caption(
    "Customer Churn Prediction | Built using Python, Scikit-Learn and Streamlit"
)