
import json
from pathlib import Path

import pandas as pd
import requests

from src.data_preprocessing import (
    ALL_COLS,
    DROP_SENSORS,
    SETTING_COLS,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "test_FD001.txt"

API_URL = "http://127.0.0.1:8000/predict_fleet"


def main():
    print("=" * 55)
    print("INDUSTRIAL PREDICTIVE MAINTENANCE")
    print("FLEET-WIDE PREDICTION TEST")
    print("=" * 55)

    # 1. Load NASA test dataset
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=ALL_COLS,
    )

    # 2. Remove inactive sensors and settings
    df = df.drop(
        columns=list(DROP_SENSORS) + list(SETTING_COLS)
    )

    print(f"\nTotal telemetry records: {len(df)}")
    print(f"Total engines: {df['unit_id'].nunique()}")

    # 3. Convert records into JSON-compatible data
    records = json.loads(
        df.to_json(orient="records")
    )

    payload = {"records": records}

    print("\nSending fleet telemetry to FastAPI...")

    # 4. Request fleet predictions
    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=180,
        )
        response.raise_for_status()

    except requests.exceptions.RequestException as error:
        print("\nAPI REQUEST FAILED")
        print(error)

        if getattr(error, "response", None) is not None:
            print(error.response.text)

        return

    result = response.json()

    # 5. Display fleet summary
    print("\n" + "=" * 55)
    print("FLEET PREDICTION RESULTS")
    print("=" * 55)

    print("Total engines evaluated:", result["total_engines"])
    print(
        "Total telemetry records:",
        result["total_telemetry_records"],
    )

    print("\nHEALTH DISTRIBUTION")

    for status, count in result["health_distribution"].items():
        print(f"{status}: {count}")

    # 6. Display engine-wise predictions
    predictions = pd.DataFrame(result["predictions"])

    print("\nENGINE PREDICTION SUMMARY")
    print(
        predictions[
            [
                "unit_id",
                "current_cycle",
                "predicted_rul",
                "health_status",
            ]
        ].to_string(index=False)
    )

    # 7. Display highest maintenance priorities
    priority = pd.DataFrame(result["maintenance_priority"])

    print("\nTOP 10 MAINTENANCE PRIORITIES")
    print(
        priority.head(10)[
            [
                "unit_id",
                "current_cycle",
                "predicted_rul",
                "health_status",
                "maintenance_urgency",
            ]
        ].to_string(index=False)
    )

    # 8. Verify expected results
    print("\n" + "=" * 55)
    if result["total_engines"] == 100:
        print("SUCCESS: All 100 engines were evaluated.")
    else:
        print(
            "CHECK REQUIRED: Expected 100 engines, "
            f"received {result['total_engines']}."
        )

    if len(predictions) == result["total_engines"]:
        print("SUCCESS: Engine prediction count is consistent.")

    if sum(result["health_distribution"].values()) == result["total_engines"]:
        print("SUCCESS: Health distribution counts are consistent.")

    print("=" * 55)


if __name__ == "__main__":
    main()
