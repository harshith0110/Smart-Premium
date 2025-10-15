import streamlit as st
import joblib
import pickle
import pandas as pd
import datetime
from pathlib import Path

st.title("SmartPremium Insurance Premium Predictor")
st.markdown("Enter customer details below to predict insurance premium.")

# Resolve paths safely
SRC_DIR = Path("src")
PIPELINE_PATH = SRC_DIR / "pipeline.pkl"
FEATURES_PATH = SRC_DIR / "feature_columns.pkl"

# Load the trained pipeline
pipeline = joblib.load(PIPELINE_PATH)

# Load the feature columns names saved during training
with open(FEATURES_PATH, "rb") as f:
    feature_columns = pickle.load(f)

# Define numeric columns (adjust these if your training schema differs)
numeric_cols = [
    "Age",
    "Vehicle Age",
    "Insurance Duration",
    "Previous Claims",
    "Exercise Frequency",
    "Credit Score",
]

# Define sensible defaults for inputs (used if a column is missing from UI but exists in model)
numeric_defaults = {
    "Age": 30,
    "Vehicle Age": 5,
    "Insurance Duration": 5,
    "Previous Claims": 0,
    "Exercise Frequency": 3,
    "Credit Score": 700,
}
categorical_defaults = {
    "id": "1",
    "Gender": "Male",
    "Marital Status": "Single",
    "Occupation": "Employee",
    "Education Level": "Bachelor",
    "Property Type": "Apartment",
    "Location": "Urban",
    "Smoking Status": "No",
    "Customer Feedback": "",
    "Policy Start Date": datetime.date.today().strftime("%Y-%m-%d"),
}

# Collect user inputs for known fields
inputs = {}
inputs["id"] = st.text_input("Customer ID", categorical_defaults["id"])
inputs["Gender"] = st.selectbox("Gender", ["Male", "Female"], index=0)
inputs["Age"] = st.number_input("Age", min_value=18, max_value=120, value=numeric_defaults["Age"])
inputs["Marital Status"] = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"], index=0)
inputs["Occupation"] = st.text_input("Occupation", categorical_defaults["Occupation"])
inputs["Education Level"] = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD", "Other"], index=1)
inputs["Property Type"] = st.selectbox("Property Type", ["Apartment", "House", "Condo", "Other"], index=0)
inputs["Location"] = st.text_input("Location", categorical_defaults["Location"])
inputs["Vehicle Age"] = st.number_input("Vehicle Age (years)", min_value=0, max_value=50, value=numeric_defaults["Vehicle Age"])
inputs["Insurance Duration"] = st.number_input("Insurance Duration (years)", min_value=1, max_value=50, value=numeric_defaults["Insurance Duration"])
inputs["Smoking Status"] = st.selectbox("Smoking Status", ["Yes", "No"], index=1)
inputs["Exercise Frequency"] = st.number_input("Exercise Frequency (times per week)", min_value=0, max_value=21, value=numeric_defaults["Exercise Frequency"])
inputs["Credit Score"] = st.number_input("Credit Score", min_value=300, max_value=850, value=numeric_defaults["Credit Score"])
inputs["Previous Claims"] = st.number_input("Previous Claims", min_value=0, max_value=100, value=numeric_defaults["Previous Claims"])
inputs["Customer Feedback"] = st.text_input("Customer Feedback", categorical_defaults["Customer Feedback"])
policy_start_date = st.date_input("Policy Start Date", datetime.date.today())
inputs["Policy Start Date"] = policy_start_date.strftime("%Y-%m-%d")  # ensure string format

# Build an input row that matches exactly the model's expected feature columns
row = {}
for col in feature_columns:
    if col in inputs:
        val = inputs[col]
        if col in numeric_cols:
            # Always convert to number, fallback to 0 if conversion fails
            try:
                val = float(val)
            except (ValueError, TypeError):
                val = 0
            row[col] = val
        else:
            row[col] = str(val) if val is not None else ""
    else:
        # Provide safe defaults if the model expects columns not exposed in the UI
        if col in numeric_cols:
            row[col] = numeric_defaults.get(col, 0)
        else:
            row[col] = categorical_defaults.get(col, "")

input_df = pd.DataFrame([row])

# Ensure all numeric columns are present and are numbers
for col in numeric_cols:
    if col not in input_df.columns:
        input_df[col] = 0
    input_df[col] = pd.to_numeric(input_df[col], errors="coerce").fillna(0)

# Ensure all non-numeric columns are strings
for col in input_df.columns:
    if col not in numeric_cols:
        input_df[col] = input_df[col].astype(str).fillna("")

# Show a preview for debugging
with st.expander("Show model input row"):
    st.write(input_df)

if st.button("Predict Premium"):
    try:
        prediction = pipeline.predict(input_df)[0]
        st.success(f"Estimated Premium: ₹ {prediction:,.2f}")
    except Exception as e:
        st.error(f"Prediction error: {e}")