from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Load the trained model and scaler
try:
    model = joblib.load('svm_diabetes_model.pkl')
    scaler = joblib.load('scaler.pkl')
    logger.info("Model and scaler loaded successfully.")
except Exception as e:
    logger.error(f"Error loading model or scaler: {str(e)}")
    raise Exception(f"Failed to load model or scaler: {str(e)}")

# Load the dataset to initialize label encoders
try:
    df = pd.read_csv('diabetes_prediction.csv')
    logger.info("Dataset loaded for label encoding.")
except Exception as e:
    logger.error(f"Error loading dataset: {str(e)}")
    raise Exception(f"Failed to load dataset: {str(e)}")

# Initialize label encoders for categorical features
label_encoders = {}
categorical_columns = ['gender', 'smoking_history']
for col in categorical_columns:
    le = LabelEncoder()
    le.fit(df[col])
    label_encoders[col] = le
    logger.info(f"Label encoder initialized for {col}.")

# Define the input data model
class DiabetesInput(BaseModel):
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    smoking_history: str
    bmi: float
    HbA1c_level: float
    blood_glucose_level: float

# Prediction endpoint
@app.post("/predict")
async def predict_diabetes(data: DiabetesInput):
    try:
        # Convert input data to dictionary
        input_data = data.dict()
        logger.info(f"Received input data: {input_data}")

        # Encode categorical features
        for col in categorical_columns:
            if input_data[col] not in label_encoders[col].classes_:
                logger.error(f"Invalid value for {col}: {input_data[col]}")
                raise HTTPException(status_code=400, detail=f"Invalid value for {col}: {input_data[col]}")
            input_data[col] = label_encoders[col].transform([input_data[col]])[0]

        # Create feature array in the correct order
        features = [
            input_data['gender'],
            input_data['age'],
            input_data['hypertension'],
            input_data['heart_disease'],
            input_data['smoking_history'],
            input_data['bmi'],
            input_data['HbA1c_level'],
            input_data['blood_glucose_level']
        ]
        features_array = np.array([features])
        logger.info(f"Features prepared: {features}")

        # Scale the features
        features_scaled = scaler.transform(features_array)
        logger.info("Features scaled successfully.")

        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0] if hasattr(model, "predict_proba") else None
        logger.info(f"Prediction: {prediction}, Probability: {probability}")

        # Prepare response
        result = {
            "diabetes_prediction": int(prediction),
            "probability": [float(prob) for prob in probability] if probability is not None else None
        }
        return result

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}