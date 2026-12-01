
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_preprocessing import ALL_COLS, DROP_SENSORS, SETTING_COLS
from src.feature_engineering import add_rolling_features


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    """Resolve relative paths from the project root."""
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def evaluate_test_data(
    test_data_path="data/test_FD001.txt",
    rul_truth_path="data/RUL_FD001.txt",
    model_path="models/xgboost_rul_model.json",
    feature_cols_path="models/feature_columns.pkl",
):

    # 1. Resolve and validate file paths
    test_data_path = resolve_path(test_data_path)
    rul_truth_path = resolve_path(rul_truth_path)
    model_path = resolve_path(model_path)
    feature_cols_path = resolve_path(feature_cols_path)

    required_files = [
        test_data_path,
        rul_truth_path,
        model_path,
        feature_cols_path,
    ]

    for file_path in required_files:
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # 2. Load test telemetry and actual RUL values
    print("Loading test telemetry and true RUL values...")

    df_test_raw = pd.read_csv(
        test_data_path,
        sep=r"\s+",
        header=None,
        names=ALL_COLS
    )

    y_true = pd.read_csv(
        rul_truth_path,
        sep=r"\s+",
        header=None,
        names=["true_RUL"]
    )["true_RUL"].to_numpy()

    if df_test_raw.empty or len(y_true) == 0:
        raise ValueError(
            "Test dataset or RUL labels are empty."
        )

    if df_test_raw.isna().any().any():
        raise ValueError(
            "Test dataset contains missing values."
        )

    if not np.isfinite(
        df_test_raw.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Test dataset contains infinite values."
        )

    if not np.isfinite(y_true).all():
        raise ValueError(
            "Actual RUL labels contain invalid values."
        )

    if (y_true < 0).any():
        raise ValueError(
            "Actual RUL values cannot be negative."
        )

    # 3. Clean inactive sensors and operational settings
    print("Preprocessing test sensor data...")

    cols_to_drop = DROP_SENSORS + SETTING_COLS

    df_test_clean = df_test_raw.drop(
        columns=cols_to_drop
    )

    sensor_cols = [
        col for col in df_test_clean.columns
        if col.startswith("sensor_")
    ]

    if len(sensor_cols) != 14:
        raise ValueError(
            f"Expected 14 active sensors, found {len(sensor_cols)}."
        )

    # 4. Generate the same features used during training
    print("Generating rolling and lag features...")

    df_test_feats = add_rolling_features(
        df_test_clean,
        sensor_cols=sensor_cols
    )

    # 5. Load saved feature columns and trained model
    print("Loading trained XGBoost model...")

    feature_cols = joblib.load(feature_cols_path)

    if not isinstance(feature_cols, list) or not feature_cols:
        raise ValueError(
            "Saved feature-column file is invalid."
        )

    if len(feature_cols) != len(set(feature_cols)):
        raise ValueError(
            "Saved feature list contains duplicate columns."
        )

    missing_features = [
        col for col in feature_cols
        if col not in df_test_feats.columns
    ]

    if missing_features:
        raise ValueError(
            f"Test data is missing expected features: {missing_features}"
        )

    if len(feature_cols) != 84:
        raise ValueError(
            f"Expected 84 features, found {len(feature_cols)}."
        )

    model = xgb.XGBRegressor()
    model.load_model(str(model_path))

    # 6. Select the latest available cycle for each engine
    latest_indices = (
        df_test_feats
        .groupby("unit_id")["cycle"]
        .idxmax()
    )

    latest_cycles = (
        df_test_feats
        .loc[latest_indices]
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # 7. Validate engine count against actual RUL labels
    total_engines = latest_cycles["unit_id"].nunique()

    if total_engines != len(y_true):
        raise ValueError(
            f"Engine count ({total_engines}) does not match "
            f"RUL label count ({len(y_true)})."
        )

    X_test_latest = latest_cycles.loc[:, feature_cols]

    if not np.isfinite(
        X_test_latest.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Test features contain invalid numerical values."
        )

    # 8. Predict remaining useful life
    print("Predicting remaining useful life...")

    predictions = np.clip(
    model.predict(X_test_latest),
    0,
    125
)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Model generated invalid predictions."
        )

    # 9. Cap actual RUL using the same target limit as training
    y_true_capped = np.minimum(y_true, 125)

    # 10. Calculate evaluation metrics
    rmse = np.sqrt(
        mean_squared_error(y_true_capped, predictions)
    )

    mae = mean_absolute_error(
        y_true_capped,
        predictions
    )

    print("\n================ TEST SET PERFORMANCE ================")
    print(f"Total Test Engines Evaluated: {total_engines}")
    print(f"Input Features:               {len(feature_cols)}")
    print(f"Test RMSE:                    {rmse:.2f} cycles")
    print(f"Test MAE:                     {mae:.2f} cycles")
    print("======================================================\n")

    # 11. Compare individual engine predictions
    sample_comparison = pd.DataFrame(
        {
            "unit_id": latest_cycles["unit_id"],
            "last_cycle": latest_cycles["cycle"],
            "predicted_RUL": np.round(predictions, 1),
            "actual_RUL": y_true_capped,
            "error": np.round(
                predictions - y_true_capped, 1
            ),
        }
    )

    sample_comparison["absolute_error"] = (
        sample_comparison["error"].abs()
    )

    print("Sample Engine Predictions (First 5 engines):")
    print(sample_comparison.head().to_string(index=False))

    print("\nEvaluation completed successfully!")

    return {
        "rmse": rmse,
        "mae": mae,
        "total_engines": total_engines,
        "predictions": predictions,
        "actual_rul": y_true_capped,
        "comparison": sample_comparison,
    }


if __name__ == "__main__":
    evaluate_test_data()
