from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.feature_engineering import add_rolling_features


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_rul_model.json"
FEATURE_PATH = PROJECT_ROOT / "models" / "feature_columns.pkl"

MIN_HISTORY_RECORDS = 20
MAX_RUL = 125

SENSOR_COLS = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]

MODEL = None
FEATURE_COLS = None


# ============================================================
# 2. LOAD MODEL WHEN FASTAPI STARTS
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, FEATURE_COLS

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Trained model not found: {MODEL_PATH}. "
            "Please train the model first."
        )

    if not FEATURE_PATH.is_file():
        raise RuntimeError(
            f"Feature columns not found: {FEATURE_PATH}."
        )

    FEATURE_COLS = joblib.load(FEATURE_PATH)

    if not isinstance(FEATURE_COLS, list) or len(FEATURE_COLS) != 84:
        raise RuntimeError(
            "Invalid feature schema. Expected 84 model features."
        )

    MODEL = xgb.XGBRegressor()
    MODEL.load_model(str(MODEL_PATH))

    print("XGBoost model loaded successfully.")
    print(f"Loaded {len(FEATURE_COLS)} model features.")

    yield

    MODEL = None
    FEATURE_COLS = None

    print("API application shut down.")


# ============================================================
# 3. INITIALIZE FASTAPI
# ============================================================

app = FastAPI(
    title="IoT Predictive Maintenance - RUL API",
    description=(
        "Predict Remaining Useful Life (RUL) for individual engines "
        "and complete fleets using the trained XGBoost model."
    ),
    version="2.1.0",
    lifespan=lifespan,
)


# ============================================================
# 4. TELEMETRY REQUEST SCHEMAS
# ============================================================

class TelemetryRecord(BaseModel):
    unit_id: int = Field(gt=0)
    cycle: int = Field(gt=0)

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


# ============================================================
# 5. SHARED VALIDATION AND PREDICTION HELPERS
# ============================================================

def records_to_dataframe(records: List[TelemetryRecord]) -> pd.DataFrame:
    """Convert validated Pydantic telemetry records into a DataFrame."""

    rows = [
        record.model_dump() if hasattr(record, "model_dump") else record.dict()
        for record in records
    ]

    return pd.DataFrame(rows)


def validate_engine_history(df: pd.DataFrame, unit_id: int) -> pd.DataFrame:
    """Validate one engine's telemetry history and return it cycle-sorted."""

    if df.empty:
        raise ValueError(f"Engine {unit_id} has no telemetry records.")

    if len(df) < MIN_HISTORY_RECORDS:
        raise ValueError(
            f"Engine {unit_id} has {len(df)} records; "
            f"at least {MIN_HISTORY_RECORDS} are required."
        )

    if df["unit_id"].nunique() != 1:
        raise ValueError(
            f"Engine {unit_id} history contains multiple engine IDs."
        )

    missing_sensors = [
        sensor for sensor in SENSOR_COLS if sensor not in df.columns
    ]
    if missing_sensors:
        raise ValueError(
            f"Engine {unit_id} is missing sensors: {missing_sensors}"
        )

    if df["cycle"].duplicated().any():
        raise ValueError(
            f"Engine {unit_id} contains duplicate cycle numbers."
        )

    sensor_values = df[SENSOR_COLS].to_numpy(dtype=float)
    if not np.isfinite(sensor_values).all():
        raise ValueError(
            f"Engine {unit_id} contains non-finite sensor readings."
        )

    return df.sort_values("cycle").reset_index(drop=True)


def classify_health(predicted_rul: float) -> tuple[str, str]:
    """Apply the project's existing prototype health thresholds."""

    if predicted_rul > 75:
        return "Healthy", "Standard operational monitoring"

    if predicted_rul > 25:
        return "Warning", "Schedule maintenance inspection"

    return (
        "Critical",
        "Arrange immediate maintenance assessment "
        "and follow site safety procedures",
    )


def predict_one_engine(df: pd.DataFrame, unit_id: int) -> dict:
    """
    Generate rolling features and predict RUL for one engine.
    This helper is shared by the individual and fleet endpoints.
    """

    if MODEL is None or FEATURE_COLS is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not ready.",
        )

    try:
        engine_df = validate_engine_history(df, unit_id)

        df_features = add_rolling_features(
            engine_df,
            sensor_cols=SENSOR_COLS,
        )

        if df_features.empty:
            raise ValueError("Feature engineering returned no records.")

        latest_index = df_features["cycle"].idxmax()
        latest_record = df_features.loc[[latest_index]]

        missing_features = [
            col for col in FEATURE_COLS
            if col not in latest_record.columns
        ]
        if missing_features:
            raise RuntimeError(
                f"Required model features are missing: {missing_features}"
            )

        X_input = latest_record.loc[:, FEATURE_COLS]

        if not np.isfinite(X_input.to_numpy(dtype=float)).all():
            raise ValueError(
                "Generated model features contain invalid numeric values."
            )

        predicted_rul = float(MODEL.predict(X_input)[0])
        predicted_rul = float(np.clip(predicted_rul, 0, MAX_RUL))

        health_status, urgency = classify_health(predicted_rul)

        return {
            "unit_id": int(unit_id),
            "current_cycle": int(latest_record["cycle"].iloc[0]),
            "predicted_rul": round(predicted_rul, 1),
            "health_status": health_status,
            "maintenance_urgency": urgency,
        }

    except HTTPException:
        raise
    except (ValueError, KeyError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid telemetry history for engine {unit_id}: {error}",
        ) from error
    except (RuntimeError, xgb.core.XGBoostError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed for engine {unit_id}: {error}",
        ) from error


# ============================================================
# 6. HEALTH-CHECK ENDPOINT
# ============================================================

@app.get("/")
def health_check():
    return {
        "status": "online",
        "model": "XGBoost Regressor (FD001)",
        "model_loaded": MODEL is not None,
        "individual_prediction_endpoint": "/predict_rul",
        "fleet_prediction_endpoint": "/predict_fleet",
    }


# ============================================================
# 7. INDIVIDUAL ENGINE PREDICTION
# ============================================================

@app.post("/predict_rul")
def predict_rul(payload: TelemetryBatch):
    """Predict RUL for one engine, preserving the existing API contract."""

    if MODEL is None or FEATURE_COLS is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not ready.",
        )

    if not payload.records:
        raise HTTPException(
            status_code=400,
            detail="Empty telemetry payload provided.",
        )

    df = records_to_dataframe(payload.records)

    engine_ids = df["unit_id"].unique()
    if len(engine_ids) != 1:
        raise HTTPException(
            status_code=400,
            detail=(
                "Submit telemetry records for one engine per request. "
                "Use /predict_fleet for multiple engines."
            ),
        )

    unit_id = int(engine_ids[0])
    return predict_one_engine(df, unit_id)


# ============================================================
# 8. FLEET-WIDE PREDICTION
# ============================================================

@app.post("/predict_fleet")
def predict_fleet(payload: TelemetryBatch):
    """
    Predict RUL for every engine represented in the telemetry batch.

    The request contains records for multiple engines. Each engine is
    processed independently using the same feature engineering and model.
    """

    if MODEL is None or FEATURE_COLS is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not ready.",
        )

    if not payload.records:
        raise HTTPException(
            status_code=400,
            detail="Empty fleet telemetry payload provided.",
        )

    fleet_df = records_to_dataframe(payload.records)

    if not np.isfinite(
        fleet_df[SENSOR_COLS].to_numpy(dtype=float)
    ).all():
        raise HTTPException(
            status_code=422,
            detail="Fleet telemetry contains non-finite sensor readings.",
        )

    predictions = []

    # Process each engine independently so rolling features never mix
    # readings from different engines.
    for unit_id, engine_df in fleet_df.groupby("unit_id", sort=True):
        prediction = predict_one_engine(
            engine_df.copy(),
            int(unit_id),
        )
        predictions.append(prediction)

    if not predictions:
        raise HTTPException(
            status_code=422,
            detail="No valid engine histories were found in the payload.",
        )

    predictions_df = pd.DataFrame(predictions)

    health_counts = (
        predictions_df["health_status"]
        .value_counts()
        .to_dict()
    )

    # Include zero-count categories for a consistent dashboard response.
    health_distribution = {
        "Healthy": int(health_counts.get("Healthy", 0)),
        "Warning": int(health_counts.get("Warning", 0)),
        "Critical": int(health_counts.get("Critical", 0)),
    }

    # Lowest predicted RUL appears first (highest maintenance priority).
    priority_predictions = sorted(
        predictions,
        key=lambda item: item["predicted_rul"],
    )

    return {
        "total_engines": len(predictions),
        "total_telemetry_records": int(len(fleet_df)),
        "health_distribution": health_distribution,
        "predictions": predictions,
        "maintenance_priority": priority_predictions,
    }
