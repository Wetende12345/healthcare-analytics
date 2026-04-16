from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
from datetime import datetime
import uvicorn

load_dotenv()
app = FastAPI(title="Healthcare Analytics API", version="1.0")

# Load model
try:
    model = joblib.load("model.pkl")
    print("✅ Model loaded successfully")
except:
    print("❌ Model not found! Train it first.")
    model = None

engine = create_engine(os.getenv("DATABASE_URL"))

class PredictionInput(BaseModel):
    Age: int
    Gender: str
    Blood_Type: str
    Medical_Condition: str
    Admission_Type: str
    Insurance_Provider: str
    Medication: str
    # Length of Stay will be calculated if dates are provided, but for simplicity we accept it directly

@app.get("/")
async def root():
    return {
        "message": "Healthcare Analytics API is running! 🎉",
        "model_accuracy": "≈ 35% (expected on this synthetic data)",
        "retrain_endpoint": "/retrain"
    }

@app.post("/predict")
async def predict(patient: dict):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert input to DataFrame
        df = pd.DataFrame([patient])
        
        # Add basic feature engineering (same as training)
        if 'Date of Admission' in df.columns and 'Discharge Date' in df.columns:
            df['Date of Admission'] = pd.to_datetime(df['Date of Admission'])
            df['Discharge Date'] = pd.to_datetime(df['Discharge Date'])
            df['Length of Stay (days)'] = (df['Discharge Date'] - df['Date of Admission']).dt.days
            df = df.drop(columns=['Date of Admission', 'Discharge Date'])
        
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df).max()
        
        return {
            "prediction": prediction,
            "confidence": round(float(probability), 4),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

@app.post("/retrain")
async def retrain_model():
    """Endpoint to retrain the model (called every Saturday by cron)"""
    try:
        from model import train_model
        global model
        model = train_model()
        return {
            "status": "success",
            "message": "Model retrained successfully",
            "time": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# For local testing
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
