import pandas as pd
import numpy as np

# NASA C-MAPSS columns definition
INDEX_COLS = ["unit_id", "cycle"]
SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Sensors with near-zero variance across FD001 (flat readings)
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10", 
                "sensor_16", "sensor_18", "sensor_19"]

def load_and_preprocess_train_data(filepath: str, rul_cap: int = 125) -> pd.DataFrame:
    """
    Loads raw C-MAPSS train file, calculates RUL target, 
    applies piece-wise capping, and drops constant columns.
    """
    # 1. Load data
    df = pd.read_csv(filepath, sep=r"\s+", header=None, names=ALL_COLS)
    
    # 2. Calculate Remaining Useful Life (RUL) for training engines
    max_cycles = df.groupby("unit_id")["cycle"].max().reset_index()
    max_cycles.rename(columns={"cycle": "max_cycle"}, inplace=True)
    
    df = df.merge(max_cycles, on="unit_id", how="left")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    df.drop(columns=["max_cycle"], inplace=True)
    
    # 3. Piece-wise linear RUL capping
    df["RUL"] = df["RUL"].apply(lambda x: rul_cap if x > rul_cap else x)
    
    # 4. Drop non-informative constant sensor columns & operational settings
    cols_to_drop = DROP_SENSORS + SETTING_COLS
    df.drop(columns=cols_to_drop, inplace=True)
    
    return df

if __name__ == "__main__":
    df_clean = load_and_preprocess_train_data("data/train_FD001.txt")
    print(f"Cleaned dataset shape: {df_clean.shape}")
    print(f"Remaining active sensors: {[c for c in df_clean.columns if 'sensor' in c]}")
    print(df_clean.head())