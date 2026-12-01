
import numpy as np
import pandas as pd
from collections.abc import Sequence


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: Sequence[str],
    window_sizes: Sequence[int] = (5, 20)
) -> pd.DataFrame:
    """
    Computes rolling mean, rolling standard deviation, and lag differences
    per engine unit (unit_id) to prevent data leakage across machines.

    Features generated:
        1. Rolling mean for each sensor and window.
        2. Rolling standard deviation for each sensor and window.
        3. Five-record lag differences for each sensor.

    Args:
        df: Input DataFrame containing engine telemetry.
        sensor_cols: List of sensor columns.
        window_sizes: Rolling windows (default: 5 and 20).

    Returns:
        DataFrame containing original data and engineered features.

    Raises:
        ValueError: If input data or feature configuration is invalid.
    """

    # 1. Validate input DataFrame
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # 2. Validate required columns
    if not isinstance(sensor_cols, Sequence) or isinstance(
        sensor_cols, (str, bytes)
    ):
        raise ValueError("sensor_cols must be a sequence of column names.")

    sensor_cols = list(sensor_cols)

    required_cols = ["unit_id", "cycle"]

    if not sensor_cols:
        raise ValueError("At least one sensor column is required.")

    if len(sensor_cols) != len(set(sensor_cols)):
        raise ValueError("Duplicate sensor columns provided.")

    missing_cols = [
        col for col in required_cols + sensor_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    # 3. Validate rolling windows
    window_sizes = tuple(window_sizes)

    if not window_sizes:
        raise ValueError("At least one rolling window is required.")

    if any(
        not isinstance(w, (int, np.integer))
        or isinstance(w, (bool, np.bool_))
        or w <= 0
        for w in window_sizes
    ):
        raise ValueError(
            "Rolling windows must be positive integers."
        )

    if len(window_sizes) != len(set(window_sizes)):
        raise ValueError("Duplicate rolling windows provided.")

    # 4. Validate engine IDs and cycles
    if df[required_cols].isna().any().any():
        raise ValueError(
            "Engine IDs and cycle values cannot be missing."
        )

    for col in required_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(
                f"{col} must contain numeric values."
            )

        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"{col} contains invalid or infinite values."
            )

    if (df[required_cols] <= 0).any().any():
        raise ValueError(
            "Engine IDs and cycle values must be positive."
        )

    if (
        (df["unit_id"] % 1 != 0).any()
        or (df["cycle"] % 1 != 0).any()
    ):
        raise ValueError(
            "Engine IDs and cycle values must be integers."
        )

    # 5. Validate sensor readings
    for col in sensor_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(
                f"Sensor column '{col}' must be numeric."
            )

    if not np.isfinite(
        df[sensor_cols].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Sensor readings contain missing or infinite values."
        )

    # 6. Check duplicate engine-cycle records
    if df.duplicated(
        subset=["unit_id", "cycle"]
    ).any():
        raise ValueError(
            "Duplicate engine-cycle records detected."
        )

    # 7. Copy, sort and reset index
    df_out = (
        df.copy()
        .sort_values(
            by=["unit_id", "cycle"]
        )
        .reset_index(drop=True)
    )

    # 8. Generate rolling features
    for window in window_sizes:

        grouped = df_out.groupby(
            "unit_id",
            sort=False
        )[sensor_cols]

        # Rolling Mean
        rolling_mean = (
            grouped
            .rolling(
                window=window,
                min_periods=1
            )
            .mean()
            .reset_index(level=0, drop=True)
        )

        rolling_mean.columns = [
            f"{col}_roll_mean_{window}"
            for col in sensor_cols
        ]

        # Rolling Standard Deviation
        rolling_std = (
            grouped
            .rolling(
                window=window,
                min_periods=1
            )
            .std()
            .fillna(0)
            .reset_index(level=0, drop=True)
        )

        rolling_std.columns = [
            f"{col}_roll_std_{window}"
            for col in sensor_cols
        ]

        df_out = pd.concat(
            [df_out, rolling_mean, rolling_std],
            axis=1
        )

    # 9. Generate five-record lag differences
    lag_diff = (
        df_out.groupby(
            "unit_id",
            sort=False
        )[sensor_cols]
        .diff(periods=5)
        .fillna(0)
    )

    lag_diff.columns = [
        f"{col}_lag_diff_5"
        for col in sensor_cols
    ]

    df_out = pd.concat(
        [df_out, lag_diff],
        axis=1
    )

    return df_out


# Standalone execution
if __name__ == "__main__":

    from src.data_preprocessing import (
        load_and_preprocess_train_data
    )

    # Load preprocessed training dataset
    df_raw = load_and_preprocess_train_data(
        "data/train_FD001.txt"
    )

    # Identify the 14 retained sensor columns
    sensors = [
        col for col in df_raw.columns
        if col.startswith("sensor_")
    ]

    # Generate engineered features
    df_features = add_rolling_features(
        df_raw,
        sensor_cols=sensors
    )

    # Display results
    generated_features = (
        df_features.shape[1] - df_raw.shape[1]
    )

    print("\nFeature engineering completed successfully!")

    print(f"\nOriginal shape: {df_raw.shape}")

    print(f"Engineered shape: {df_features.shape}")

    print(f"Original sensors: {len(sensors)}")

    print(f"Generated features: {generated_features}")

    print(f"Total model input features: {len(sensors) + generated_features}")

    print("\nMissing values:", df_features.isna().sum().sum())

    print("\nGenerated feature examples:")

    print([
        col for col in df_features.columns
        if "roll" in col or "lag" in col
    ][:10])

    print("\nFirst five records:")
    print(df_features.head())
