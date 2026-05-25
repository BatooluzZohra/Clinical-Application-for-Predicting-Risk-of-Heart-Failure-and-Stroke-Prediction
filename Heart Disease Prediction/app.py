import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load models and preprocessor
preprocessor = joblib.load("preprocessor.pkl")
hf_model = joblib.load("random_forest_heart_failure.pkl")
stroke_model = joblib.load("random_forest_stroke.pkl")


# Define expected columns
EXPECTED_COLUMNS = [
    "Age", "Gender", "BMI", "Smoking_Status", "Alcohol_Consumption", "Physical_Activity",
    "Hypertension", "Diabetes", "Family_History", "Systolic_BP", "Diastolic_BP",
    "LDL_Cholesterol", "HDL_Cholesterol", "Total_Cholesterol", "Fasting_Blood_Glucose",
    "HbA1c", "Serum_Creatinine", "ECG_Findings", "Atrial_Fibrillation", "Carotid_Artery_Stenosis",
    "Ejection_Fraction", "BNP_Levels", "Shortness_of_Breath", "Swelling_in_Legs", "Fatigue",
    "Severe_Headache", "Sudden_Weakness", "Difficulty_Speaking", "Vision_Problems", "Loss_of_Balance"
]

# Define categorical and numerical columns
CATEGORICAL_COLUMNS = ["Gender", "Smoking_Status", "Alcohol_Consumption", "Physical_Activity", "ECG_Findings"]
NUMERIC_COLUMNS = list(set(EXPECTED_COLUMNS) - set(CATEGORICAL_COLUMNS))

# Mapping numeric values back to categorical labels (if needed)
CATEGORICAL_MAPPING = {
    "Gender": {"1": "Male", "0": "Female"},
    "Smoking_Status": {"0": "Never Smoker", "1": "Former Smoker", "2": "Current Smoker"},
    "Alcohol_Consumption": {"0": "No", "1": "Yes"},
    "Physical_Activity": {"0": "None", "1": "Low", "2": "Moderate", "3": "High"},
    "ECG_Findings": {"0": "Normal", "1": "Abnormal"}
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    patient_data = {}

    # Extract data from HTML form
    for key in EXPECTED_COLUMNS:
        value = request.form.get(key, "").strip()
        
        if key in CATEGORICAL_COLUMNS:
            patient_data[key] = CATEGORICAL_MAPPING[key].get(value, value) if value else "Unknown"
        else:
            patient_data[key] = pd.to_numeric(value, errors='coerce') if value else np.nan

    # Ensure all expected columns are present
    for key in EXPECTED_COLUMNS:
        if key not in patient_data or pd.isna(patient_data[key]):
            patient_data[key] = 0  # Set default values for missing inputs

    # Convert to DataFrame
    patient_df = pd.DataFrame([patient_data])

    # Ensure categorical values are properly set
    for col in CATEGORICAL_COLUMNS:
        if patient_df[col].values[0] not in CATEGORICAL_MAPPING[col].values():
            patient_df[col] = "Unknown"

    # Apply preprocessing
    patient_features = preprocessor.transform(patient_df)

    # Make predictions
    hf_risk = hf_model.predict_proba(patient_features)[0][1] * 100
    stroke_risk = stroke_model.predict_proba(patient_features)[0][1] * 100

    return render_template('result.html', hf_risk=hf_risk, stroke_risk=stroke_risk)

if __name__ == '__main__':
    app.run(debug=True)
