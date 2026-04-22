import streamlit as st
import pandas as pd
import joblib

model = joblib.load('model_heart_disease.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('columns.pkl')

st.title('Heart Stroke Prediction')
st.markdown('Provide the following details')

age = st.slider('Age',18,100,40)
sex = st.selectbox('Sex',['M','F'])
chest_pain = st.selectbox("Chest Pain Type",['ATA','NAP','TA','ASY'])
resting_bp = st.number_input('Resting Blood Pressure (mm Hg)',80,200,120)
cholesterol = st.number_input('Cholesterol (mg/dL)',100,600,200)
fasting_bs = st.selectbox("Fasting Blood Sugar >  120 mg/dL", [0,1])
resting_ecg = st.selectbox('Resting ECG', ['Normal','ST','LVH'])
max_hr = st.slider('Max Heart Rate',60,220,150)
exercise_angina = st.selectbox('Exercise-Induced Angina',['Y','N'])
oldpeak = st.slider('Oldpeak (ST Depression)', 0.0,6.0,1.0)
st_slope = st.selectbox('ST Slope', ['Up','Flat','Down'])

# Prediction button
if st.button('Predict Heart Disease Risk'):
    # Prepare input data
    input_data = pd.DataFrame({
        'Age': [age],
        'Sex': [1 if sex == 'M' else 0],  # Encode M=1, F=0
        'ChestPainType': [chest_pain],
        'RestingBP': [resting_bp],
        'Cholesterol': [cholesterol],
        'FastingBS': [fasting_bs],
        'RestingECG': [resting_ecg],
        'MaxHR': [max_hr],
        'ExerciseAngina': [1 if exercise_angina == 'Y' else 0],  # Encode Y=1, N=0
        'Oldpeak': [oldpeak],
        'ST_Slope': [st_slope]
    })
    
    # One-hot encode categorical variables
    input_encoded = pd.get_dummies(input_data, columns=['ChestPainType', 'RestingECG', 'ST_Slope'])
    
    # Ensure all expected columns are present
    for col in expected_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    
    # Reorder columns to match training data
    input_encoded = input_encoded[expected_columns]
    
    # Scale the features
    input_scaled = scaler.transform(input_encoded)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]
    
    # Display results
    st.subheader('Prediction Results')
    if prediction == 1:
        st.error(f'⚠️ High Risk of Heart Disease (Probability: {prediction_proba[1]:.2%})')
        st.markdown('**Recommendation:** Please consult with a healthcare professional for further evaluation.')
    else:
        st.success(f'✅ Low Risk of Heart Disease (Probability: {prediction_proba[0]:.2%})')
        st.markdown('**Note:** This is not a medical diagnosis. Maintain a healthy lifestyle.')
    
    # Show input summary
    st.subheader('Input Summary')
    st.json(input_data.to_dict('records')[0])