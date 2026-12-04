# Electricity Bill Prediction - Streamlit App

# Step 1 - Import libraries
import streamlit as st
import pandas as pd
import joblib

# Step 2 - Load saved model
model = joblib.load("electricity_model.pkl")

# Step 3 - Application title
st.title("Electricity Bill Prediction")

st.write("Enter your household details below:")

# Step 4 - Occupants input
occupants = st.number_input(
    "Number of Occupants",
    min_value=1,
    max_value=20,
    value=3
)

# Step 5 - Units consumed input
units = st.number_input(
    "Monthly Units Consumed",
    min_value=1,
    max_value=1000,
    value=160
)

# Step 6 - Appliances input
appliances = st.number_input(
    "Number of Electrical Appliances",
    min_value=1,
    max_value=50,
    value=7
)

# Step 7 - Prediction button
if st.button("Predict Electricity Bill"):

    input_data = pd.DataFrame({
        'Occupants': [occupants],
        'Units_Consumed': [units],
        'Appliances': [appliances]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Monthly Electricity Bill: ₹{prediction[0]:.2f}"
    )

# Footer
st.write("---")
st.write("Polynomial Regression using Machine Learning")
