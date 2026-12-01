
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.data_preprocessing import load_and_preprocess_train_data
from src.feature_engineering import add_rolling_features


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "train_FD001.txt"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "xgboost_rul_model.json"
FEATURE_PATH = MODEL_DIR / "feature_columns.pkl"


def calculate_metrics(y_true, predictions):
    """Calculate RMSE and MAE."""
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    mae = mean_absolute_error(y_true, predictions)

    return rmse, mae


def create_censored_validation_data(
    df_raw,
    validation_units,
    sensor_cols
):
    """
    Simulate engines whose sensor histories stop before failure.

    The model sees only records up to the selected cutoff.
    RUL at that cutoff is retained as the ground-truth target.
    """

    rng = np.random.default_rng(42)

    censored_parts = []
    cutoff_percentages = []

    for unit in validation_units:

        engine_df = df_raw[
            df_raw["unit_id"] == unit
        ].copy()

        max_cycle = int(engine_df["cycle"].max())

        if max_cycle < 2:
            raise ValueError(
                f"Engine {unit} has insufficient cycles."
            )

        # Select a reproducible cutoff between 60% and 90%
        # of the engine's complete observed lifetime.
        cutoff_fraction = rng.uniform(0.60, 0.90)

        cutoff_cycle = int(
            max_cycle * cutoff_fraction
        )

        cutoff_cycle = max(
            1,
            min(cutoff_cycle, max_cycle - 1)
        )

        # Keep only sensor history up to the cutoff.
        truncated_engine = engine_df[
            engine_df["cycle"] <= cutoff_cycle
        ].copy()

        censored_parts.append(truncated_engine)

        cutoff_percentages.append(
            (cutoff_cycle / max_cycle) * 100
        )

    censored_raw = pd.concat(
        censored_parts,
        ignore_index=True
    )

    # Generate features using only the available history.
    censored_features = add_rolling_features(
        censored_raw,
        sensor_cols=sensor_cols
    )

    # Select the last available record for each engine.
    final_indices = (
        censored_features
        .groupby("unit_id")["cycle"]
        .idxmax()
    )

    censored_final = (
        censored_features
        .loc[final_indices]
        .sort_values("unit_id")
    )

    return censored_final, cutoff_percentages


def train_rul_model():

    # 1. Load and preprocess training data
    print("Loading and preprocessing training data...")

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_PATH}"
        )

    df_raw = load_and_preprocess_train_data(
        str(DATA_PATH)
    )

    sensor_cols = [
        col for col in df_raw.columns
        if col.startswith("sensor_")
    ]

    if len(sensor_cols) != 14:
        raise ValueError(
            f"Expected 14 sensors, found {len(sensor_cols)}."
        )

    # 2. Feature engineering
    print("Extracting rolling and lag features...")

    df_feat = add_rolling_features(
        df_raw,
        sensor_cols=sensor_cols
    )

    # 3. Validate generated features
    drop_cols = ["unit_id", "cycle", "RUL"]

    feature_cols = [
        col for col in df_feat.columns
        if col not in drop_cols
    ]

    if len(feature_cols) != 84:
        raise ValueError(
            f"Expected 84 model features, "
            f"but found {len(feature_cols)}."
        )

    if df_feat[feature_cols].isna().any().any():
        raise ValueError(
            "Feature dataset contains missing values."
        )

    if not np.isfinite(
        df_feat[feature_cols].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Feature dataset contains infinite values."
        )

    # 4. Randomized engine-level training/validation split
    unique_units = np.sort(
        df_feat["unit_id"].unique()
    )

    if len(unique_units) < 2:
        raise ValueError(
            "At least two engine units are required."
        )

    rng = np.random.default_rng(42)

    shuffled_units = rng.permutation(unique_units)

    split_index = int(len(shuffled_units) * 0.8)

    if split_index == 0 or split_index == len(shuffled_units):
        raise ValueError(
            "Invalid training and validation split."
        )

    train_units = shuffled_units[:split_index]
    val_units = shuffled_units[split_index:]

    train_df = df_feat[
        df_feat["unit_id"].isin(train_units)
    ]

    val_df = df_feat[
        df_feat["unit_id"].isin(val_units)
    ]

    if train_df.empty or val_df.empty:
        raise ValueError(
            "Training or validation dataset is empty."
        )

    # 5. Separate features and target
    X_train = train_df[feature_cols]
    y_train = train_df["RUL"]

    X_val = val_df[feature_cols]
    y_val = val_df["RUL"]

    print("\n--- Dataset Information ---")

    print(f"Total engines: {len(unique_units)}")
    print(f"Training engines: {len(train_units)}")
    print(f"Validation engines: {len(val_units)}")

    print(f"Training rows: {X_train.shape[0]}")
    print(f"Validation rows: {X_val.shape[0]}")

    print(f"Total input features: {len(feature_cols)}")

    # 6. Initialize XGBoost Regressor
    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="hist"
    )

    # 7. Train the model
    print("\nTraining XGBoost Regressor...")

    model.fit(
        X_train,
        y_train
    )

    # 8. Evaluate across all validation cycles
    val_preds_all = model.predict(X_val)

    rmse_all, mae_all = calculate_metrics(
        y_val,
        val_preds_all
    )

    # 9. Simulate censored validation engines
    print("\nCreating simulated censored validation data...")

    censored_final, cutoff_percentages = (
        create_censored_validation_data(
            df_raw,
            val_units,
            sensor_cols
        )
    )

    X_val_censored = censored_final[feature_cols]
    y_val_censored = censored_final["RUL"]

    censored_predictions = model.predict(
        X_val_censored
    )

    rmse_censored, mae_censored = calculate_metrics(
        y_val_censored,
        censored_predictions
    )

    # 10. Display evaluation results
    print("\n--- Validation Performance ---")

    print("\nAll-cycle validation:")
    print(f"RMSE: {rmse_all:.2f} cycles")
    print(f"MAE:  {mae_all:.2f} cycles")

    print("\nSimulated censored validation:")
    print(f"RMSE: {rmse_censored:.2f} cycles")
    print(f"MAE:  {mae_censored:.2f} cycles")

    print(
        "Average engine history observed before prediction: "
        f"{np.mean(cutoff_percentages):.1f}%"
    )

    # 11. Save trained model and feature columns
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save_model(
        str(MODEL_PATH)
    )

    joblib.dump(
        feature_cols,
        FEATURE_PATH
    )

    print("\n--- Model Artifacts Saved ---")

    print(f"Model: {MODEL_PATH}")
    print(f"Features: {FEATURE_PATH}")

    print("\nTraining completed successfully!")

    return model


if __name__ == "__main__":

    train_rul_model()
