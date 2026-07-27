import streamlit as st

st.set_page_config(
    page_title="Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Dashboard")

st.write(
    """
Welcome to the Customer Churn Prediction Dashboard.

This application predicts whether a telecom customer is likely to churn using a machine learning model.
"""
)

st.divider()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", "78.68%")

with col2:
    st.metric("Precision", "62.42%")

with col3:
    st.metric("Recall", "49.73%")

with col4:
    st.metric("F1 Score", "55.36%")

st.divider()

st.info(
    "Use the navigation menu to access the Prediction, Model Performance, EDA, and About pages."
)