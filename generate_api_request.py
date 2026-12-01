import pandas as pd
import json

from src.data_preprocessing import (
    ALL_COLS,
    DROP_SENSORS,
    SETTING_COLS
)

df = pd.read_csv(
    "data/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=ALL_COLS
)

engine_data = df[df["unit_id"] == 1].head(20)

engine_data = engine_data.drop(
    columns=DROP_SENSORS + SETTING_COLS
)

payload = {
    "records": engine_data.to_dict(orient="records")
}

print(json.dumps(payload, indent=2))