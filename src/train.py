import os
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.data_preprocessing import load_and_preprocess_train_data
from src.feature_engineering import add_rolling_features

def train_rul_model():
    print("Loading and preprocessing training data...")
    df_raw = load_and_preprocess_train_data("data/train_FD001.txt")
    sensor_cols = [c for c in df_raw.columns if "sensor" in c]
    
    print("Extracting rolling and lag features...")
    df_feat = add_rolling_features(df_raw, sensor_cols=sensor_cols)
    
    # 1. Group-based split (Engine units 1-80 for training, 81-100 for validation)
    train_units = df_feat["unit_id"].unique()[:80]
    val_units = df_feat["unit_id"].unique()[80:]
    
    train_df = df_feat[df_feat["unit_id"].isin(train_units)]
    val_df = df_feat[df_feat["unit_id"].isin(val_units)]
    
    # 2. Separate features (X) and target (y)
    drop_cols = ["unit_id", "cycle", "RUL"]
    feature_cols = [col for col in df_feat.columns if col not in drop_cols]
    
    X_train = train_df[feature_cols]
    y_train = train_df["RUL"]
    
    X_val = val_df[feature_cols]
    y_val = val_df["RUL"]
    
    print(f"Training set: {X_train.shape[0]} rows | Validation set: {X_val.shape[0]} rows")
    print(f"Total input features: {len(feature_cols)}")
    
    # 3. Initialize and train XGBoost Regressor
    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="hist"
    )
    
    print("Training XGBoost Regressor...")
    model.fit(X_train, y_train)
    
    # 4. Evaluate on validation engines
    val_preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, val_preds))
    mae = mean_absolute_error(y_val, val_preds)
    
    print("\n--- Validation Performance ---")
    print(f"RMSE: {rmse:.2f} cycles")
    print(f"MAE:  {mae:.2f} cycles")
    
    # 5. Save model and feature list artifacts
    os.makedirs("models", exist_ok=True)
    model_path = "models/xgboost_rul_model.json"
    model.save_model(model_path)
    
    joblib.dump(feature_cols, "models/feature_columns.pkl")
    print(f"\nModel saved successfully to {model_path}")
    print("Feature list saved to models/feature_columns.pkl")

if __name__ == "__main__":
    train_rul_model()