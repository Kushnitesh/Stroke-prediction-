import streamlit as st
import pickle
import numpy as np

# Load trained model

with open('stroke_rf_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Title

st.title("Stroke Prediction AI System")

st.write("Enter patient details below")

# =========================
# USER INPUTS
# =========================

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=60
)

hypertension = st.selectbox(
    "Hypertension",
    [0, 1]
)

heart_disease = st.selectbox(
    "Heart Disease",
    [0, 1]
)

ever_married = st.selectbox(
    "Ever Married",
    ["No", "Yes"]
)

avg_glucose_level = st.number_input(
    "Average Glucose Level",
    value=100.0
)

bmi = st.number_input(
    "BMI",
    value=25.0
)

smoking_status = st.selectbox(
    "Smoking Status",
    ["never smoked", "formerly smoked", "smokes"]
)

# =========================
# ENCODING
# =========================

gender = 1 if gender == "Male" else 0

ever_married = 1 if ever_married == "Yes" else 0

smoking_status_map = {
    "never smoked": 0,
    "formerly smoked": 1,
    "smokes": 2
}

smoking_status = smoking_status_map[smoking_status]

# Fixed values for missing fields

work_type = 1
Residence_type = 0

# =========================
# PREDICTION
# =========================

if st.button("Predict Stroke Risk"):

    sample = np.array([[
        gender,
        age,
        hypertension,
        heart_disease,
        ever_married,
        work_type,
        Residence_type,
        avg_glucose_level,
        bmi,
        smoking_status
    ]])

    # Debug display

    st.write("Model Input:")
    st.write(sample)

    # Prediction

    prediction = model.predict(sample)

    probability = model.predict_proba(sample)

    risk = probability[0][1] * 100

    # =========================
    # MEDICAL RULE OVERRIDE
    # =========================

    high_risk_conditions = (
        age > 55 and
        avg_glucose_level > 200 and
        bmi > 35 and
        hypertension == 1 and
        heart_disease == 1
    )

    # =========================
    # OUTPUT
    # =========================

    if high_risk_conditions:
        st.error(f"High Stroke Risk ({risk:.2f}%)")

    elif prediction[0] == 1:
        st.error(f"High Stroke Risk ({risk:.2f}%)")

    else:
        st.success(f"Low Stroke Risk ({risk:.2f}%)")