import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.data_preprocessing import ALL_COLS, DROP_SENSORS, SETTING_COLS


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "test_FD001.txt"

DEFAULT_API_URL = "http://127.0.0.1:8000/predict_rul"

MIN_HISTORY_RECORDS = 20
MAX_RUL = 125
ACTIVE_SENSOR_COUNT = 14

HEALTH_COLORS = {
    "Healthy": "#16a34a",
    "Warning": "#d97706",
    "Critical": "#dc2626",
}

st.set_page_config(
    page_title="Industrial Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }
        .main-header {
            font-size: 2rem;
            font-weight: 750;
            margin-bottom: 0.15rem;
        }
        .main-subtitle {
            color: #94a3b8;
            font-size: 0.95rem;
            margin-bottom: 1rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.07);
            border: 1px solid rgba(128, 128, 128, 0.18);
            padding: 14px 16px;
            border-radius: 12px;
        }
        div[data-testid="stAlert"] {
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DATA LOADING AND VALIDATION
# ============================================================

@st.cache_data(show_spinner=False)
def load_test_fleet_data(file_path: str) -> pd.DataFrame:
    """Load and validate the NASA C-MAPSS FD001 test telemetry."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"NASA test dataset not found: {path}\n"
            "Check that data/test_FD001.txt exists in the project."
        )

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=ALL_COLS,
    )

    if df.empty:
        raise ValueError("The NASA test dataset is empty.")

    if df.shape[1] != len(ALL_COLS):
        raise ValueError(
            f"Unexpected dataset column count: {df.shape[1]} "
            f"(expected {len(ALL_COLS)})."
        )

    columns_to_drop = list(DROP_SENSORS) + list(SETTING_COLS)
    missing_drop_columns = [
        col for col in columns_to_drop if col not in df.columns
    ]
    if missing_drop_columns:
        raise ValueError(
            f"Expected preprocessing columns are missing: "
            f"{missing_drop_columns}"
        )

    df = df.drop(columns=columns_to_drop)

    required_columns = {"unit_id", "cycle"}
    missing_required = required_columns.difference(df.columns)
    if missing_required:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_required)}"
        )

    sensor_columns = [
        col for col in df.columns if col.startswith("sensor_")
    ]
    if len(sensor_columns) != ACTIVE_SENSOR_COUNT:
        raise ValueError(
            f"Expected {ACTIVE_SENSOR_COUNT} active sensors, "
            f"but found {len(sensor_columns)}."
        )

    if df.isna().any().any():
        raise ValueError("The cleaned dataset contains missing values.")

    numeric_values = df.select_dtypes(include=np.number).to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("The dataset contains invalid numeric values.")

    if (df["unit_id"] <= 0).any() or (df["cycle"] <= 0).any():
        raise ValueError("Engine IDs and cycle numbers must be positive.")

    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records were found.")

    return df


# ============================================================
# 4. FASTAPI INTEGRATION
# ============================================================

@st.cache_data(ttl=60, show_spinner=False)
def get_engine_prediction(api_url: str, records_json: str) -> dict:
    """
    Send one engine's telemetry history to FastAPI.
    Cache successful predictions for 60 seconds.
    """

    records = json.loads(records_json)

    if not isinstance(records, list) or not records:
        raise ValueError("No telemetry records were provided.")

    if len(records) < MIN_HISTORY_RECORDS:
        raise ValueError(
            f"At least {MIN_HISTORY_RECORDS} telemetry records are required."
        )

    expected_unit = int(records[-1]["unit_id"])
    expected_cycle = int(records[-1]["cycle"])

    response = requests.post(
        api_url,
        json={"records": records},
        timeout=15,
    )
    response.raise_for_status()

    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("The API returned an unexpected response format.")

    required_fields = [
        "unit_id",
        "current_cycle",
        "predicted_rul",
        "health_status",
        "maintenance_urgency",
    ]
    missing_fields = [
        field for field in required_fields if field not in result
    ]
    if missing_fields:
        raise ValueError(
            f"API response is missing fields: {missing_fields}"
        )

    if int(result["unit_id"]) != expected_unit:
        raise ValueError("API returned a prediction for a different engine.")

    if int(result["current_cycle"]) != expected_cycle:
        raise ValueError("API returned an unexpected cycle number.")

    predicted_rul = float(result["predicted_rul"])
    if not np.isfinite(predicted_rul) or not 0 <= predicted_rul <= MAX_RUL:
        raise ValueError(
            f"API returned an invalid RUL value: {predicted_rul}"
        )

    if result["health_status"] not in HEALTH_COLORS:
        raise ValueError(
            f"Unknown health status: {result['health_status']}"
        )

    if not isinstance(result["maintenance_urgency"], str):
        raise ValueError("API returned an invalid maintenance recommendation.")

    return result


@st.cache_data(ttl=300, show_spinner=False)
def get_fleet_predictions(api_url: str, records_json: str) -> dict:
    """
    Request predictions for all engines in the dataset.
    Results are cached for five minutes to avoid repeated fleet inference
    during ordinary Streamlit reruns.
    """

    records = json.loads(records_json)

    if not isinstance(records, list) or not records:
        raise ValueError("No fleet telemetry records were provided.")

    response = requests.post(
        api_url,
        json={"records": records},
        timeout=180,
    )
    response.raise_for_status()

    result = response.json()

    required_fields = [
        "total_engines",
        "total_telemetry_records",
        "health_distribution",
        "predictions",
        "maintenance_priority",
    ]
    missing_fields = [
        field for field in required_fields if field not in result
    ]
    if missing_fields:
        raise ValueError(
            f"Fleet API response is missing fields: {missing_fields}"
        )

    predictions = result["predictions"]
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("Fleet API returned no engine predictions.")

    predictions_df = pd.DataFrame(predictions)
    required_prediction_fields = {
        "unit_id",
        "current_cycle",
        "predicted_rul",
        "health_status",
        "maintenance_urgency",
    }
    missing_prediction_fields = required_prediction_fields.difference(
        predictions_df.columns
    )
    if missing_prediction_fields:
        raise ValueError(
            "Fleet predictions are missing fields: "
            f"{sorted(missing_prediction_fields)}"
        )

    if int(result["total_engines"]) != len(predictions_df):
        raise ValueError(
            "Fleet API engine count does not match prediction records."
        )

    if predictions_df["unit_id"].duplicated().any():
        raise ValueError("Fleet API returned duplicate engine predictions.")

    if not predictions_df["health_status"].isin(HEALTH_COLORS).all():
        raise ValueError("Fleet API returned an unknown health status.")

    rul_values = predictions_df["predicted_rul"].astype(float).to_numpy()
    if (
        not np.isfinite(rul_values).all()
        or (rul_values < 0).any()
        or (rul_values > MAX_RUL).any()
    ):
        raise ValueError("Fleet API returned invalid RUL values.")

    return result


def get_error_message(error: Exception) -> str:
    """Convert common API and application errors into readable messages."""

    if isinstance(error, requests.exceptions.Timeout):
        return (
            "The prediction API timed out. Check whether FastAPI is running "
            "and try again."
        )

    if isinstance(error, requests.exceptions.ConnectionError):
        return (
            "Cannot connect to FastAPI. Start the backend in another terminal "
            "using: uvicorn src.api:app --reload"
        )

    if isinstance(error, requests.exceptions.HTTPError):
        response = error.response
        if response is not None:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            return f"API returned HTTP {response.status_code}: {detail}"

    if isinstance(error, requests.exceptions.RequestException):
        return f"API communication failed: {error}"

    return f"Prediction error: {error}"


# ============================================================
# 5. SIDEBAR AND FLEET SELECTION
# ============================================================

st.sidebar.title("⚙️ Fleet Controls")
st.sidebar.caption("Industrial engine monitoring prototype")

api_url = st.sidebar.text_input(
    "Prediction API endpoint",
    value=os.getenv("RUL_API_URL", DEFAULT_API_URL),
).strip()

if not api_url.startswith(("http://", "https://")):
    st.error("Enter a valid API URL beginning with http:// or https://.")
    st.stop()

try:
    df_test = load_test_fleet_data(str(DATA_PATH))
except (FileNotFoundError, ValueError, OSError) as error:
    st.error(f"Dataset loading failed: {error}")
    st.info(
        "Expected project structure: project_root/data/test_FD001.txt "
        "and project_root/src/dashboard.py"
    )
    st.stop()

sensor_cols = [
    col for col in df_test.columns if col.startswith("sensor_")
]
available_units = sorted(df_test["unit_id"].unique().tolist())

if not available_units:
    st.error("No engine records were found in the dataset.")
    st.stop()

st.sidebar.subheader("Engine Selection")
selected_unit = st.sidebar.selectbox(
    "Select Engine Unit ID",
    available_units,
    format_func=lambda unit: f"Engine Unit {int(unit)}",
)

engine_data = (
    df_test[df_test["unit_id"] == selected_unit]
    .sort_values("cycle")
    .reset_index(drop=True)
)

if engine_data.empty:
    st.error("No telemetry records are available for this engine.")
    st.stop()

latest_cycle = int(engine_data["cycle"].max())
record_count = len(engine_data)

st.sidebar.info(
    f"**Selected Engine:** Unit {int(selected_unit)}\n\n"
    f"**Latest cycle:** {latest_cycle}\n\n"
    f"**Available readings:** {record_count}"
)

if st.sidebar.button("↻ Refresh Prediction", use_container_width=True):
    get_engine_prediction.clear()
    get_fleet_predictions.clear()
    st.rerun()

st.sidebar.divider()
st.sidebar.caption(
    "Dataset: NASA C-MAPSS FD001\n\n"
    "Model: XGBoost Regressor\n\n"
    "Active inputs: 14 sensor measurements"
)


# ============================================================
# 6. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-header">⚙️ Industrial Predictive Maintenance</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="main-subtitle">'
    "Engine fleet monitoring, sensor analytics and Remaining Useful Life estimation"
    "</div>",
    unsafe_allow_html=True,
)
st.caption("Monitoring mode: Historical NASA C-MAPSS FD001 dataset")


# ============================================================
# 7. GENERATE SELECTED-ENGINE PREDICTION
# ============================================================

prediction_result = None
prediction_error = None

if record_count < MIN_HISTORY_RECORDS:
    prediction_error = (
        f"This engine has {record_count} records. "
        f"The current API requires at least {MIN_HISTORY_RECORDS} records."
    )
else:
    records_json = engine_data.to_json(orient="records")

    with st.spinner(
        f"Analyzing telemetry for Engine {int(selected_unit)}..."
    ):
        try:
            prediction_result = get_engine_prediction(api_url, records_json)
        except Exception as error:
            prediction_error = get_error_message(error)

if prediction_error:
    st.error(prediction_error)


# ============================================================
# 8. FLEET-WIDE PREDICTIONS
# ============================================================

fleet_result = None
fleet_error = None

fleet_api_url = api_url.rsplit("/", 1)[0] + "/predict_fleet"
fleet_records_json = df_test.to_json(orient="records")

with st.spinner("Generating fleet-wide predictions for all engines..."):
    try:
        fleet_result = get_fleet_predictions(
            fleet_api_url,
            fleet_records_json,
        )
    except Exception as error:
        fleet_error = get_error_message(error)


# ============================================================
# 9. FLEET OVERVIEW
# ============================================================

total_engines = len(available_units)
total_records = len(df_test)
total_sensors = len(sensor_cols)

st.subheader("Fleet Overview")
metric_1, metric_2, metric_3, metric_4 = st.columns(4)

metric_1.metric("Total Engines", f"{total_engines:,}")
metric_2.metric("Telemetry Records", f"{total_records:,}")
metric_3.metric("Active Sensors", f"{total_sensors}")
metric_4.metric("Selected Engine Cycles", f"{latest_cycle:,}")


if fleet_error:
    st.warning(
        "Fleet-wide predictions are currently unavailable: "
        f"{fleet_error}"
    )
elif fleet_result:
    st.subheader("Fleet Health Distribution")

    health_counts = fleet_result["health_distribution"]
    healthy_count = int(health_counts.get("Healthy", 0))
    warning_count = int(health_counts.get("Warning", 0))
    critical_count = int(health_counts.get("Critical", 0))

    fleet_col_1, fleet_col_2, fleet_col_3 = st.columns(3)
    fleet_col_1.metric("Healthy Engines", healthy_count)
    fleet_col_2.metric("Warning Engines", warning_count)
    fleet_col_3.metric("Critical Engines", critical_count)

    distribution_df = pd.DataFrame(
        {
            "Health Status": ["Healthy", "Warning", "Critical"],
            "Engines": [healthy_count, warning_count, critical_count],
        }
    )

    chart_col, summary_col = st.columns([1.2, 1])

    with chart_col:
        fleet_chart = px.bar(
            distribution_df,
            x="Health Status",
            y="Engines",
            color="Health Status",
            color_discrete_map=HEALTH_COLORS,
            text="Engines",
            title="Engine Health Across the Fleet",
            template="plotly_dark",
        )
        fleet_chart.update_layout(
            height=350,
            showlegend=False,
            xaxis_title="Health Classification",
            yaxis_title="Number of Engines",
            margin=dict(l=20, r=20, t=60, b=20),
        )
        fleet_chart.update_traces(textposition="outside")
        st.plotly_chart(
            fleet_chart,
            use_container_width=True,
            key="fleet_health_distribution_chart",
        )

    with summary_col:
        st.markdown("#### Fleet Prediction Summary")
        st.write(
            f"**Engines evaluated:** {fleet_result['total_engines']}"
        )
        st.write(
            "**Telemetry records:** "
            f"{int(fleet_result['total_telemetry_records']):,}"
        )

        total_predicted = int(fleet_result["total_engines"])
        if total_predicted:
            critical_pct = critical_count / total_predicted * 100
            warning_pct = warning_count / total_predicted * 100
            healthy_pct = healthy_count / total_predicted * 100

            st.write(f"**Healthy:** {healthy_pct:.1f}%")
            st.write(f"**Warning:** {warning_pct:.1f}%")
            st.write(f"**Critical:** {critical_pct:.1f}%")

        st.caption(
            "Health categories use the project's prototype RUL thresholds; "
            "they are not validated industrial safety limits."
        )

    fleet_predictions_df = pd.DataFrame(fleet_result["predictions"])
    fleet_predictions_df = fleet_predictions_df.sort_values(
        "predicted_rul",
        ascending=True,
    )

    st.divider()
    st.subheader("Maintenance Priority – Fleet Engines")
    st.caption(
        "Engines are ordered by predicted RUL, from lowest to highest."
    )

    priority_view = fleet_predictions_df[
        [
            "unit_id",
            "current_cycle",
            "predicted_rul",
            "health_status",
            "maintenance_urgency",
        ]
    ].copy()

    priority_view = priority_view.rename(
        columns={
            "unit_id": "Engine ID",
            "current_cycle": "Current Cycle",
            "predicted_rul": "Predicted RUL (cycles)",
            "health_status": "Health Status",
            "maintenance_urgency": "Recommended Action",
        }
    )

    # Compact labels prevent long recommendations from being cut off in
    # the fleet table. The full recommendation remains available below
    # in the selected-engine assessment and in the downloaded CSV.
    priority_view["Recommended Action"] = priority_view["Health Status"].map(
        {
            "Healthy": "Standard monitoring",
            "Warning": "Schedule inspection",
            "Critical": "Immediate maintenance assessment",
        }
    )

    status_filter = st.selectbox(
        "Filter engines by health status",
        ["All", "Critical", "Warning", "Healthy"],
        key="fleet_health_filter",
    )

    if status_filter != "All":
        priority_view = priority_view[
            priority_view["Health Status"] == status_filter
        ]

    fleet_table_left, fleet_table_right = st.columns([1, 1], gap="small")

    with fleet_table_left:
        st.dataframe(
            priority_view[
                ["Engine ID", "Current Cycle", "Predicted RUL (cycles)"]
            ],
            use_container_width=True,
            hide_index=True,
            height=420,
            column_config={
                "Engine ID": st.column_config.NumberColumn(width="small"),
                "Current Cycle": st.column_config.NumberColumn(
                    label="Cycle",
                    width="small",
                ),
                "Predicted RUL (cycles)": st.column_config.NumberColumn(
                    label="RUL",
                    format="%.1f",
                    width="small",
                ),
            },
        )

    with fleet_table_right:
        st.dataframe(
            priority_view[["Health Status", "Recommended Action"]],
            use_container_width=True,
            hide_index=True,
            height=420,
            column_config={
                "Health Status": st.column_config.TextColumn(
                    label="Status",
                    width="small",
                ),
                "Recommended Action": st.column_config.TextColumn(
                    label="Action",
                    width="medium",
                ),
            },
        )

    st.caption(
        "The two tables share the same row order. Action labels are concise "
        "summaries; the selected-engine panel and CSV export retain the full "
        "maintenance recommendation."
    )

    st.download_button(
        "⬇️ Download Fleet Predictions CSV",
        data=fleet_predictions_df.to_csv(index=False).encode("utf-8"),
        file_name="fleet_rul_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )


st.divider()


# ============================================================
# 10. SELECTED ENGINE HEALTH METRICS
# ============================================================

st.subheader(f"Engine Health Analysis — Unit {int(selected_unit)}")

col_1, col_2, col_3, col_4 = st.columns(4)

col_1.metric("Engine ID", f"Unit #{int(selected_unit)}")
col_2.metric("Current Cycle", f"{latest_cycle:,}")

if prediction_result:
    rul_value = float(prediction_result["predicted_rul"])
    health_status = prediction_result["health_status"]
    urgency = prediction_result["maintenance_urgency"]

    col_3.metric("Predicted RUL", f"{rul_value:.1f}", help="Measured in cycles")
    col_4.metric("Health Status", health_status)

    if health_status == "Healthy":
        st.success(f"ENGINE HEALTH: {health_status} — {urgency}")
    elif health_status == "Warning":
        st.warning(f"ENGINE HEALTH: {health_status} — {urgency}")
    else:
        st.error(f"ENGINE HEALTH: {health_status} — {urgency}")

    st.caption(
        "Health thresholds are prototype classification rules, "
        "not validated industrial safety limits."
    )
else:
    col_3.metric("Predicted RUL", "Unavailable")
    col_4.metric("Health Status", "Unavailable")

st.divider()


# ============================================================
# 11. DASHBOARD TABS
# ============================================================

overview_tab, analytics_tab, telemetry_tab, info_tab = st.tabs(
    [
        "📊 Overview",
        "📈 Sensor Analytics",
        "📋 Telemetry Log",
        "ℹ️ Model & API Info",
    ]
)


# ============================================================
# 12. OVERVIEW TAB
# ============================================================

with overview_tab:
    st.subheader("Remaining Useful Life Assessment")

    if prediction_result:
        rul_value = float(prediction_result["predicted_rul"])
        health_status = prediction_result["health_status"]
        urgency = prediction_result["maintenance_urgency"]
        gauge_color = HEALTH_COLORS[health_status]

        gauge_col, details_col = st.columns([1.25, 1])

        with gauge_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=rul_value,
                    number={
                        "font": {"size": 44, "color": "#1f2937"},
                        "valueformat": ".1f",
                    },
                    title={
                        "text": "Predicted RUL (cycles)",
                        "font": {"size": 17, "color": "#1f2937"},
                    },
                    gauge={
                        "axis": {
                            "range": [0, MAX_RUL],
                            "tickwidth": 1,
                            "tickcolor": "#64748b",
                            "tickfont": {"size": 11, "color": "#334155"},
                        },
                        "bar": {
                            "color": gauge_color,
                            "thickness": 0.28,
                        },
                        "bgcolor": "rgba(0,0,0,0)",
                        "borderwidth": 1,
                        "steps": [
                            {"range": [0, 25], "color": "rgba(220,38,38,0.20)"},
                            {"range": [25, 75], "color": "rgba(217,119,6,0.20)"},
                            {"range": [75, MAX_RUL], "color": "rgba(22,163,74,0.20)"},
                        ],
                        "threshold": {
                            "line": {"color": "#334155", "width": 3},
                            "thickness": 0.8,
                            "value": rul_value,
                        },
                    },
                )
            )

            fig_gauge.update_layout(
                template="plotly_white",
                height=360,
                margin=dict(l=35, r=35, t=75, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#1f2937"},
            )
            st.plotly_chart(
                fig_gauge,
                use_container_width=True,
                config={"displayModeBar": False},
                key="selected_engine_rul_gauge",
            )
            st.caption("Predicted Remaining Useful Life is measured in cycles.")

        with details_col:
            st.markdown("### Maintenance Assessment")
            st.write(f"**Engine:** Unit {int(selected_unit)}")
            st.write(f"**Latest cycle:** {latest_cycle}")
            st.write(f"**Predicted RUL:** {rul_value:.1f} cycles")
            st.write(f"**Health classification:** {health_status}")
            st.write("**Recommended action:**")
            st.info(urgency)

            st.markdown("### Classification Thresholds")
            st.write("🟢 **Healthy:** More than 75 cycles")
            st.write("🟠 **Warning:** More than 25 and up to 75 cycles")
            st.write("🔴 **Critical:** 25 cycles or fewer")
    else:
        st.warning(
            "A prediction is unavailable. Check the API connection "
            "and selected engine telemetry history."
        )

    st.divider()
    st.subheader("Selected Engine Sensor Summary")

    sensor_summary = engine_data[sensor_cols].agg(
        ["count", "mean", "std", "min", "max"]
    ).T

    sensor_summary["latest_reading"] = engine_data[sensor_cols].iloc[-1]
    sensor_summary = sensor_summary.round(3).reset_index()
    sensor_summary = sensor_summary.rename(columns={"index": "Sensor"})
    sensor_summary["count"] = sensor_summary["count"].astype(int)

    sensor_left, sensor_right = st.columns([1, 1], gap="small")

    with sensor_left:
        st.markdown("#### Reading statistics")
        st.dataframe(
            sensor_summary[["Sensor", "count", "mean", "std"]].rename(
                columns={"count": "Readings", "mean": "Mean", "std": "Std. Dev."}
            ),
            use_container_width=True,
            hide_index=True,
            height=520,
            column_config={
                "Sensor": st.column_config.TextColumn(width="small"),
                "Readings": st.column_config.NumberColumn(
                    width="small",
                    format="%d",
                ),
                "Mean": st.column_config.NumberColumn(
                    width="medium",
                    format="%.3f",
                ),
                "Std. Dev.": st.column_config.NumberColumn(
                    width="medium",
                    format="%.3f",
                ),
            },
        )

    with sensor_right:
        st.markdown("#### Reading range and latest value")
        st.dataframe(
            sensor_summary[["Sensor", "min", "max", "latest_reading"]].rename(
                columns={
                    "min": "Minimum",
                    "max": "Maximum",
                    "latest_reading": "Latest",
                }
            ),
            use_container_width=True,
            hide_index=True,
            height=520,
            column_config={
                "Sensor": st.column_config.TextColumn(width="small"),
                "Minimum": st.column_config.NumberColumn(
                    width="medium",
                    format="%.3f",
                ),
                "Maximum": st.column_config.NumberColumn(
                    width="medium",
                    format="%.3f",
                ),
                "Latest": st.column_config.NumberColumn(
                    width="medium",
                    format="%.3f",
                ),
            },
        )


# ============================================================
# 13. SENSOR ANALYTICS TAB
# ============================================================

with analytics_tab:
    st.subheader("Sensor Degradation Analysis")
    st.caption(
        "Explore sensor measurements across the selected engine's "
        "recorded operating cycles."
    )

    left_chart, right_chart = st.columns(2)

    default_sensor_1 = sensor_cols.index("sensor_2") if "sensor_2" in sensor_cols else 0
    default_sensor_2 = sensor_cols.index("sensor_4") if "sensor_4" in sensor_cols else min(1, len(sensor_cols) - 1)

    with left_chart:
        sensor_1 = st.selectbox(
            "Primary Sensor",
            sensor_cols,
            index=default_sensor_1,
            key="primary_sensor",
        )

        fig_1 = px.line(
            engine_data,
            x="cycle",
            y=sensor_1,
            markers=True,
            title=f"{sensor_1} — Operating Trend",
            template="plotly_dark",
        )
        fig_1.update_layout(
            height=370,
            xaxis_title="Operating Cycle",
            yaxis_title="Sensor Reading",
            margin=dict(l=15, r=15, t=55, b=15),
        )
        st.plotly_chart(fig_1, use_container_width=True, key="sensor_primary_trend_chart")

    with right_chart:
        sensor_2 = st.selectbox(
            "Secondary Sensor",
            sensor_cols,
            index=default_sensor_2,
            key="secondary_sensor",
        )

        fig_2 = px.line(
            engine_data,
            x="cycle",
            y=sensor_2,
            markers=True,
            title=f"{sensor_2} — Operating Trend",
            template="plotly_dark",
        )
        fig_2.update_layout(
            height=370,
            xaxis_title="Operating Cycle",
            yaxis_title="Sensor Reading",
            margin=dict(l=15, r=15, t=55, b=15),
        )
        st.plotly_chart(fig_2, use_container_width=True, key="sensor_secondary_trend_chart")

    st.divider()
    st.subheader("Sensor Correlation Analysis")

    correlation = engine_data[sensor_cols].corr()

    fig_corr = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Between Active Sensors",
        template="plotly_dark",
    )
    fig_corr.update_layout(
        height=650,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_corr, use_container_width=True, key="sensor_correlation_heatmap")

    st.caption(
        "Correlation describes statistical relationships between sensor "
        "readings in this engine history; it does not establish causation."
    )


# ============================================================
# 14. TELEMETRY LOG TAB
# ============================================================

with telemetry_tab:
    st.subheader("Raw Engine Telemetry")
    st.caption(
        f"Displaying recorded readings for Engine Unit {int(selected_unit)}."
    )

    display_count = st.selectbox(
        "Number of records to display",
        [10, 20, 50, 100],
        index=1,
    )

    telemetry_view = engine_data.tail(display_count)

    st.dataframe(
        telemetry_view,
        use_container_width=True,
        hide_index=True,
    )

    csv_data = engine_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Engine Telemetry CSV",
        data=csv_data,
        file_name=f"engine_{int(selected_unit)}_telemetry.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# 15. MODEL AND API INFORMATION TAB
# ============================================================

with info_tab:
    st.subheader("Machine Learning Configuration")

    configuration = pd.DataFrame(
        [
            {"Component": "Dataset", "Configuration": "NASA C-MAPSS FD001"},
            {"Component": "Algorithm", "Configuration": "XGBoost Regressor"},
            {"Component": "Prediction Target", "Configuration": "Remaining Useful Life (RUL)"},
            {"Component": "Active Sensors", "Configuration": "14"},
            {"Component": "Model Input Features", "Configuration": "84"},
            {"Component": "Maximum RUL", "Configuration": "125 cycles"},
            {"Component": "Backend", "Configuration": "FastAPI"},
            {"Component": "Frontend", "Configuration": "Streamlit"},
        ]
    )
    st.dataframe(configuration, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("API Connection")
    st.write(f"**Configured endpoint:** `{api_url}`")

    if prediction_result:
        st.success("API prediction completed successfully.")
        st.json(prediction_result)
    else:
        st.warning(
            "No successful prediction is available for the selected engine."
        )

    st.divider()
    st.subheader("Model Evaluation Reference")
    st.write("Previously recorded held-out NASA test results:")

    eval_col_1, eval_col_2 = st.columns(2)
    eval_col_1.metric("Test RMSE", "17.77 cycles")
    eval_col_2.metric("Test MAE", "12.66 cycles")

    st.caption(
        "These metrics were recorded during the project's model evaluation. "
        "They are not recalculated by this dashboard."
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()
st.caption(
    "Industrial Predictive Maintenance Prototype | "
    "NASA C-MAPSS FD001 | Streamlit + FastAPI + XGBoost"
)
st.caption(
    "Predictions are estimates from a historical dataset. They should not "
    "be used as the sole basis for real-world industrial safety or "
    "maintenance decisions."
)
