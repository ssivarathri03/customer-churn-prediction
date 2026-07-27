import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Model Performance",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Model Performance")

st.write("Performance of the trained Customer Churn Prediction model.")

# -----------------------------
# Metrics
# -----------------------------

col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", "78.68%")
    st.metric("Precision", "62.42%")

with col2:
    st.metric("Recall", "49.73%")
    st.metric("F1 Score", "55.36%")

st.divider()

# -----------------------------
# Confusion Matrix
# -----------------------------

st.subheader("Confusion Matrix")

cm = pd.DataFrame(
    [
        [921, 112],
        [188, 186]
    ],
    columns=["Predicted Stay", "Predicted Churn"],
    index=["Actual Stay", "Actual Churn"]
)

st.dataframe(cm, width="stretch")