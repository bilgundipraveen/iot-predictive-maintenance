
from pathlib import Path

import numpy as np
import pandas as pd


# NASA C-MAPSS FD001 column definitions
INDEX_COLS = ["unit_id", "cycle"]

SETTING_COLS = [
    "setting_1",
    "setting_2",
    "setting_3"
]

SENSOR_COLS = [
    f"sensor_{i}" for i in range(1, 22)
]

ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS


# Sensors with near-zero variance across FD001
DROP_SENSORS = [
    "sensor_1",
    "sensor_5",
    "sensor_6",
    "sensor_10",
    "sensor_16",
    "sensor_18",
    "sensor_19"
]


def load_and_preprocess_train_data(
    filepath: str,
    rul_cap: int = 125
) -> pd.DataFrame:
    """
    Load and preprocess NASA C-MAPSS FD001 training data.

    Operations:
    1. Load raw engine telemetry.
    2. Validate dataset structure and values.
    3. Calculate Remaining Useful Life (RUL).
    4. Apply piecewise linear RUL capping.
    5. Remove predefined non-informative sensors
       and operational settings.

    Args:
        filepath: Path to the raw training dataset.
        rul_cap: Maximum RUL target value (default: 125).

    Returns:
        Preprocessed Pandas DataFrame with RUL target.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the dataset or RUL cap is invalid.
    """

    # 1. Validate RUL cap
    if (
        not isinstance(rul_cap, int)
        or isinstance(rul_cap, bool)
        or rul_cap <= 0
    ):
        raise ValueError("rul_cap must be a positive integer.")

    # 2. Validate dataset path
    file_path = Path(filepath)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {file_path}"
        )

    # 3. Load raw C-MAPSS data
    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=ALL_COLS
    )

    # 4. Validate dataset structure
    if df.empty:
        raise ValueError("The training dataset is empty.")

    if len(df.columns) != len(ALL_COLS):
        raise ValueError(
            f"Expected {len(ALL_COLS)} columns, "
            f"but found {len(df.columns)}."
        )

    # 5. Convert columns to numeric values
    for col in ALL_COLS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 6. Check missing or invalid values
    if df[ALL_COLS].isna().any().any():
        raise ValueError(
            "Dataset contains missing or non-numeric values."
        )

    if not np.isfinite(df[ALL_COLS].to_numpy()).all():
        raise ValueError(
            "Dataset contains infinite values."
        )

    # 7. Validate engine IDs and operational cycles
    if (df[["unit_id", "cycle"]] <= 0).any().any():
        raise ValueError(
            "Engine IDs and cycles must be positive."
        )

    if (
        (df["unit_id"] % 1 != 0).any()
        or (df["cycle"] % 1 != 0).any()
    ):
        raise ValueError(
            "Engine IDs and cycles must be integers."
        )

    # 8. Check duplicate engine-cycle records
    if df.duplicated(
        subset=["unit_id", "cycle"]
    ).any():
        raise ValueError(
            "Duplicate engine-cycle records found."
        )

    # 9. Calculate RUL for each engine
    df["RUL"] = (
        df.groupby("unit_id")["cycle"].transform("max")
        - df["cycle"]
    )

    # 10. Apply piecewise linear RUL capping
    df["RUL"] = df["RUL"].clip(
        upper=rul_cap
    ).astype("int64")

    # 11. Remove predefined sensors and settings
    cols_to_drop = DROP_SENSORS + SETTING_COLS

    df = df.drop(
        columns=cols_to_drop
    )

    return df


# Standalone execution
if __name__ == "__main__":

    df_clean = load_and_preprocess_train_data(
        "data/train_FD001.txt"
    )

    active_sensors = [
        col for col in df_clean.columns
        if col.startswith("sensor_")
    ]

    print("\nPreprocessing completed successfully!")

    print(f"\nCleaned dataset shape: {df_clean.shape}")

    print(
        f"Remaining active sensors: {len(active_sensors)}"
    )

    print(f"Active sensor columns: {active_sensors}")

    print("\nRUL statistics:")
    print(df_clean["RUL"].describe())

    print("\nFirst five records:")
    print(df_clean.head())
