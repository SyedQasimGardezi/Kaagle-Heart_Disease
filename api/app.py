from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import os
from typing import Dict

# Initialize FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="Advanced API for predicting heart disease risk using ensemble ML models",
    version="2.0.0"
)

# Load model and scaler
current_dir = Path(__file__).parent
model_dir = current_dir.parent / "models"

MODEL_PATH = (model_dir / "model.joblib").resolve()
SCALER_PATH = (model_dir / "scaler.joblib").resolve()

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
print(f"✅ Model loaded successfully from: {MODEL_PATH}")

# Load scaler if available
scaler = None
if SCALER_PATH.exists():
    scaler = joblib.load(SCALER_PATH)
    print(f"✅ Scaler loaded successfully from: {SCALER_PATH}")
else:
    print("⚠️  No scaler found, using raw features")

def advanced_feature_engineering(X):
    """Create advanced features matching training."""
    X = X.copy()
    
    # Age-based features
    X['age_group'] = pd.cut(X['age'], bins=[0, 40, 50, 60, 100], labels=[0, 1, 2, 3])
    X['age_group'] = X['age_group'].astype(int)
    
    # Interaction features
    X['age_chol'] = X['age'] * X['chol']
    X['age_thalach'] = X['age'] * X['thalach']
    X['chol_thalach'] = X['chol'] * X['thalach']
    X['age_oldpeak'] = X['age'] * X['oldpeak']
    X['sex_cp'] = X['sex'] * X['cp']
    X['exang_oldpeak'] = X['exang'] * X['oldpeak']
    
    # Polynomial features
    X['age_squared'] = X['age'] ** 2
    X['thalach_squared'] = X['thalach'] ** 2
    X['oldpeak_squared'] = X['oldpeak'] ** 2
    X['chol_squared'] = X['chol'] ** 2
    
    # Ratio features
    X['chol_age_ratio'] = X['chol'] / (X['age'] + 1)
    X['thalach_age_ratio'] = X['thalach'] / (X['age'] + 1)
    X['oldpeak_thalach_ratio'] = X['oldpeak'] / (X['thalach'] + 1)
    
    # Binning continuous variables
    X['chol_level'] = pd.cut(X['chol'], bins=[0, 200, 240, 300, 600], labels=[0, 1, 2, 3])
    X['chol_level'] = X['chol_level'].astype(int)
    
    X['thalach_level'] = pd.cut(X['thalach'], bins=[0, 100, 140, 170, 250], labels=[0, 1, 2, 3])
    X['thalach_level'] = X['thalach_level'].astype(int)
    
    # Risk score combinations
    X['risk_score_1'] = X['age'] + X['chol']/10 + X['trestbps']/10
    X['risk_score_2'] = X['cp'] + X['exang'] + X['ca']
    
    return X

# Define request/response models
class HeartDiseaseInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

class PredictionOutput(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    confidence: float

@app.get("/")
async def read_root():
    return {
        "message": "Heart Disease Prediction API v2.0",
        "status": "running",
        "model": "Advanced Ensemble (XGBoost + LightGBM)",
        "accuracy": "77.55%",
        "recall": "92.59%",
        "roc_auc": "87.88%"
    }

@app.post("/predict", response_model=PredictionOutput)
async def predict(data: HeartDiseaseInput):
    try:
        # Convert input data to DataFrame
        input_data = data.dict()
        df = pd.DataFrame([input_data])
        
        # Apply feature engineering
        df_engineered = advanced_feature_engineering(df)
        
        # Scale features if scaler is available
        if scaler is not None:
            df_scaled = scaler.transform(df_engineered)
            df_final = pd.DataFrame(df_scaled, columns=df_engineered.columns)
        else:
            df_final = df_engineered
        
        # Make prediction
        probability = model.predict_proba(df_final)[0][1]
        prediction = int(probability > 0.5)
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.6:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        # Calculate confidence
        confidence = max(probability, 1 - probability)
        
        return {
            "prediction": prediction,
            "probability": float(probability),
            "risk_level": risk_level,
            "confidence": float(confidence)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}
