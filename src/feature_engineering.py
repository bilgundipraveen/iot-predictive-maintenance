import pandas as pd
import numpy as np
from src.data_preprocessing import load_and_preprocess_train_data

def add_rolling_features(df: pd.DataFrame, sensor_cols: list, window_sizes: list = [5, 20]) -> pd.DataFrame:
    """
    Computes rolling mean, rolling standard deviation, and lag differences 
    per engine unit (unit_id) to prevent data leakage across machines.
    """
    df_out = df.copy()
    
    # Sort strictly by unit and time cycle
    df_out = df_out.sort_values(by=["unit_id", "cycle"])
    
    for window in window_sizes:
        # 1. Rolling Mean (captures long/short-term level shifts)
        rolling_mean = (
            df_out.groupby("unit_id")[sensor_cols]
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        rolling_mean.columns = [f"{col}_roll_mean_{window}" for col in sensor_cols]
        
        # 2. Rolling Standard Deviation (captures vibration / instability)
        rolling_std = (
            df_out.groupby("unit_id")[sensor_cols]
            .rolling(window=window, min_periods=1)
            .std()
            .fillna(0)
            .reset_index(level=0, drop=True)
        )
        rolling_std.columns = [f"{col}_roll_std_{window}" for col in sensor_cols]
        
        df_out = pd.concat([df_out, rolling_mean, rolling_std], axis=1)

    # 3. Lag Difference (captures velocity of change: Current - Value_5_cycles_ago)
    lag_diff = (
        df_out.groupby("unit_id")[sensor_cols]
        .diff(periods=5)
        .fillna(0)
    )
    lag_diff.columns = [f"{col}_lag_diff_5" for col in sensor_cols]
    df_out = pd.concat([df_out, lag_diff], axis=1)

    return df_out

if __name__ == "__main__":
    df_raw = load_and_preprocess_train_data("data/train_FD001.txt")
    sensors = [c for c in df_raw.columns if "sensor" in c]
    
    df_features = add_rolling_features(df_raw, sensor_cols=sensors)
    print(f"Original shape: {df_raw.shape}")
    print(f"Engineered features shape: {df_features.shape}")
    print("New columns generated:", [c for c in df_features.columns if "roll" in c or "lag" in c][:6], "...")