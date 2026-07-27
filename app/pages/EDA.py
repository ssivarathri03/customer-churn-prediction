import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Exploratory Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Exploratory Data Analysis")

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "churn_clean.csv"

df = pd.read_csv(DATA_PATH)

st.success("Dataset Loaded Successfully!")

st.write("### Dataset Preview")
st.dataframe(df.head(), width="stretch")

st.divider()

st.subheader("Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", df.isnull().sum().sum())

st.divider()

st.subheader("Customer Churn Distribution")

churn_counts = df["Churn"].value_counts()

st.bar_chart(churn_counts)

st.divider()

st.subheader("Contract Type")

contract_counts = df["Contract"].value_counts()

st.bar_chart(contract_counts)

st.divider()

st.subheader("Internet Service")

internet_counts = df["InternetService"].value_counts()

st.bar_chart(internet_counts)

st.divider()

st.subheader("Monthly Charges")

st.bar_chart(df["MonthlyCharges"])

st.divider()

st.subheader("Total Charges")

st.bar_chart(df["TotalCharges"])

st.divider()

st.subheader("Statistical Summary")

st.dataframe(df.describe(), width="stretch")