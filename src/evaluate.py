import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_preprocessing import ALL_COLS, DROP_SENSORS, SETTING_COLS
from src.feature_engineering import add_rolling_features


def evaluate_test_data(
    test_data_path: str = "data/test_FD001.txt",
    rul_truth_path: str = "data/RUL_FD001.txt",
    model_path: str = "models/xgboost_rul_model.json",
    feature_cols_path: str = "models/feature_columns.pkl",
):
    print("Loading test telemetry and true RUL values...")
    df_test_raw = pd.read_csv(
        test_data_path, sep=r"\s+", header=None, names=ALL_COLS
    )
    y_true = pd.read_csv(
        rul_truth_path, sep=r"\s+", header=None, names=["true_RUL"]
    )["true_RUL"].values

    # Clean inactive sensors
    cols_to_drop = DROP_SENSORS + SETTING_COLS
    df_test_clean = df_test_raw.drop(columns=cols_to_drop)

    sensor_cols = [c for c in df_test_clean.columns if "sensor" in c]

    # Generate identical rolling/lag features
    print("Generating rolling features for test data...")
    df_test_feats = add_rolling_features(
        df_test_clean, sensor_cols=sensor_cols
    )

    # Load trained model and expected feature columns
    feature_cols = joblib.load(feature_cols_path)
    model = xgb.XGBRegressor()
    model.load_model(model_path)

    # In production/test evaluation, we predict RUL at the latest known cycle per engine
    latest_cycles = df_test_feats.groupby("unit_id").last().reset_index()
    X_test_latest = latest_cycles[feature_cols]

    # Predict
    preds = model.predict(X_test_latest)

    # Piece-wise cap true test RUL at 125 for parity with training bounds
    y_true_capped = np.minimum(y_true, 125)

    rmse = np.sqrt(mean_squared_error(y_true_capped, preds))
    mae = mean_absolute_error(y_true_capped, preds)

    print("\n================ TEST SET PERFORMANCE ================")
    print(f"Total Test Engines Evaluated: {len(y_true)}")
    print(f"Test RMSE:                   {rmse:.2f} cycles")
    print(f"Test MAE:                    {mae:.2f} cycles")
    print("======================================================\n")

    # Sample comparison
    sample_comparison = pd.DataFrame(
        {
            "unit_id": latest_cycles["unit_id"],
            "last_cycle": latest_cycles["cycle"],
            "predicted_RUL": np.round(preds, 1),
            "actual_RUL": y_true_capped,
            "error": np.round(preds - y_true_capped, 1),
        }
    )

    print("Sample Engine Predictions (First 5 engines):")
    print(sample_comparison.head())


if __name__ == "__main__":
    evaluate_test_data()