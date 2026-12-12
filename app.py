import streamlit as st 
import pandas as pd 
import joblib 

model = joblib.load('KNN_heart.pkl')  # Load the trained model
scaler = joblib.load('scaler.pkl')  # Load the scaler
expected_columns = joblib.load('columns.pkl') # Load the expected column names

st.title("Heart Disease Prediction App")
st.markdown("provide the following details to predict the risk of heart dis ease")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain_type = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar", ["0", "1"])
max_heart_rate = st.number_input("Maximum Heart Rate", 60, 200, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", ["Y", "N"])
oldpeak = st.number_input("Oldpeak (ST depression induced by exercise)", 0.0, 10.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    # Create a DataFrame from the user input
    raw_input = {
        'Age': age,
        'Sex': sex,
        'ChestPainType' + chest_pain_type:1,
        'RestingBP' + resting_bp : 1,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHeartRate': max_heart_rate,
        'exercise_angina'+ exercise_angina : 1,
        'oldpeak': oldpeak,
        'st_slope': st_slope
    }

    input_df  = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0  # Add missing columns with default value 0

    input_df = input_df[expected_columns]  # Reorder columns to match the training data
   
    # Scale the input data
    scaled_input = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(scaled_input)[0]

    # Display the result
    if prediction == 1:
        st.error("high risk of heart disease.")
    else:
        st.success("low risk of heart disease.")