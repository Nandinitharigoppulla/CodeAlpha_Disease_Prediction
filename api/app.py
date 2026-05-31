# api/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
import joblib
import pandas as pd
import numpy as np
import os

# ------------------------------
# Define input data schema
# ------------------------------
class PatientData(BaseModel):
    age: int
    sex: str          # "Male" or "Female"
    cp: str           # chest pain type
    trestbps: float   # resting blood pressure
    chol: float       # cholesterol
    fbs: bool         # fasting blood sugar > 120 mg/dl
    restecg: str      # resting electrocardiographic results
    thalch: float     # max heart rate achieved
    exang: bool       # exercise induced angina
    oldpeak: float    # ST depression induced by exercise
    slope: str        # slope of peak exercise ST segment
    ca: float         # number of major vessels (0-3)
    thal: str         # thalassemia: normal, fixed defect, reversable defect

# ------------------------------
# Load pipeline
# ------------------------------
MODEL_PATH = "models/heart_disease_pipeline.pkl"
if not os.path.exists(MODEL_PATH):
    raise Exception(f"Model not found at {MODEL_PATH}. Run train_model.py first.")

pipeline = joblib.load(MODEL_PATH)

# ------------------------------
# FastAPI app
# ------------------------------
app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts the presence of heart disease based on clinical parameters",
    version="1.0"
)

@app.get("/")
def root():
    return {"message": "Heart Disease Prediction API is running. Use POST /predict"}

@app.post("/predict")
def predict(patient: PatientData):
    try:
        # Convert input to DataFrame
        input_dict = patient.model_dump()
        df_input = pd.DataFrame([input_dict])
        
        # Ensure correct data types (bool -> object, etc.)
        df_input['fbs'] = df_input['fbs'].astype(bool)
        df_input['exang'] = df_input['exang'].astype(bool)
        
        # Predict
        prediction = pipeline.predict(df_input)[0]
        probability = pipeline.predict_proba(df_input)[0][1]  # probability of disease
        
        result = {
            "prediction": int(prediction),
            "disease_risk": "Positive" if prediction == 1 else "Negative",
            "probability": round(float(probability), 4),
            "message": "High risk of heart disease" if prediction == 1 else "Low risk of heart disease"
        }
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)