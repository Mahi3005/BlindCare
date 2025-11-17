from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
import json

# ------------------------
# Load Model & Threshold
# ------------------------
MODEL_PATH = "model/stroke_model.pkl"
THRESHOLD_PATH = "model/threshold.json"

model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r") as f:
    threshold = json.load(f)["threshold"]

# ------------------------
# FastAPI App
# ------------------------
app = FastAPI(
    title="BlindCare Stroke Predictor API",
    description="Private Stroke Prediction API using ML Model",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------
# Input Schema
# ------------------------
class PatientInput(BaseModel):
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    Residence_type: str   # <<---- CAPITAL R (IMPORTANT)
    avg_glucose_level: float
    bmi: float
    smoking_status: str

# ------------------------
# Prediction Endpoint
# ------------------------
@app.post("/predict")
def predict_stroke(input_data: PatientInput):
    
    # Convert to DataFrame (BEST for sklearn pipelines)
    df = pd.DataFrame([input_data.dict()])

    # Predict probability
    proba = model.predict_proba(df)[0][1]

    # Apply threshold
    prediction = 1 if proba >= threshold else 0

    return {
        "stroke_probability": float(proba),
        "threshold_used": threshold,
        "prediction": prediction,
        "result": "High Stroke Risk" if prediction == 1 else "Low Stroke Risk"
    }
