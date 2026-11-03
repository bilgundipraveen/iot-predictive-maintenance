import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="IoT Predictive Maintenance - RUL API",
    description="Real-time Remaining Useful Life (RUL) inference for industrial engines.",
    version="1.0.0"
)

# Global model and feature schema handles
MODEL = None
FEATURE_COLS = None

from src.feature_engineering import add_rolling_features

@app.on_event("startup")
def load_artifacts():
    global MODEL, FEATURE_COLS
    model_path = "models/xgboost_rul_model.json"
    features_path = "models/feature_columns.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(features_path):
        raise RuntimeError("Model or feature columns artifact not found. Please train model first.")
        
    MODEL = xgb.XGBRegressor()
    MODEL.load_model(model_path)
    FEATURE_COLS = joblib.load(features_path)
    print("XGBoost model and feature schema loaded into memory.")

class TelemetryRecord(BaseModel):
    unit_id: int
    cycle: int
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float

class TelemetryBatch(BaseModel):
    records: List[TelemetryRecord]

@app.get("/")
def health_check():
    return {"status": "online", "model": "XGBoost Regressor (FD001)"}

@app.post("/predict_rul")
def predict_rul(payload: TelemetryBatch):
    if len(payload.records) == 0:
        raise HTTPException(status_code=400, detail="Empty telemetry payload provided.")
        
    # Convert input records to DataFrame
    df = pd.DataFrame([r.dict() for r in payload.records])
    
    sensor_cols = [c for c in df.columns if "sensor" in c]
    
    # Compute dynamic rolling/lag features over received batch
    df_feats = add_rolling_features(df, sensor_cols=sensor_cols)
    
    # Extract the most recent cycle state for prediction
    latest_record = df_feats.sort_values(by="cycle").iloc[[-1]]
    
    # Align feature schema
    X_input = latest_record[FEATURE_COLS]
    
    predicted_rul = float(MODEL.predict(X_input)[0])
    predicted_rul = max(0.0, predicted_rul)  # Clip negative bounds
    
    # Determine Health Status classification
    if predicted_rul > 75:
        status = "Healthy"
        urgency = "Standard Operational Schedule"
    elif predicted_rul > 25:
        status = "Warning"
        urgency = "Schedule Inspection in Next 20 Cycles"
    else:
        status = "Critical"
        urgency = "Immediate Maintenance / Shut Down Recommended"

    return {
        "unit_id": int(latest_record["unit_id"].values[0]),
        "current_cycle": int(latest_record["cycle"].values[0]),
        "predicted_rul": round(predicted_rul, 1),
        "health_status": status,
        "maintenance_urgency": urgency
    }