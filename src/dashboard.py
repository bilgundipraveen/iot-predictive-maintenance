import os
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_preprocessing import ALL_COLS, DROP_SENSORS, SETTING_COLS

st.set_page_config(
    page_title="IoT Industrial Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ Turbofan Jet Engine Fleet Monitoring & Predictive Maintenance")
st.markdown(
    "Real-time sensor telemetry ingestion, degradation tracking, and RUL estimation."
)

API_URL = "http://127.0.0.1:8000/predict_rul"


@st.cache_data
def load_test_fleet_data():
    df_raw = pd.read_csv(
        "data/test_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS
    )
    cols_to_drop = DROP_SENSORS + SETTING_COLS
    df_clean = df_raw.drop(columns=cols_to_drop)
    return df_clean


df_test = load_test_fleet_data()

# Sidebar Fleet Selector
st.sidebar.header("Fleet Management")
available_units = sorted(df_test["unit_id"].unique())
selected_unit = st.sidebar.selectbox("Select Engine Unit ID:", available_units)

engine_data = df_test[df_test["unit_id"] == selected_unit].sort_values("cycle")
latest_cycle = int(engine_data["cycle"].max())

st.sidebar.info(
    f"Selected Engine **Unit {selected_unit}** has **{latest_cycle}** operational cycles recorded."
)

# Request Live Inference from FastAPI
payload = {"records": engine_data.to_dict(orient="records")}

with st.spinner("Connecting to FastAPI inference service..."):
    try:
        response = requests.post(API_URL, json=payload, timeout=5)
        if response.status_code == 200:
            result = response.json()
            rul_pred = result["predicted_rul"]
            health_status = result["health_status"]
            urgency = result["maintenance_urgency"]
        else:
            rul_pred, health_status, urgency = (
                None,
                "API Error",
                "Check FastAPI response.",
            )
    except Exception as e:
        rul_pred, health_status, urgency = (
            None,
            "Backend Offline",
            f"Error: {e}",
        )

# KPI Cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Engine ID", value=f"Unit #{selected_unit}")
with col2:
    st.metric(label="Current Cycle", value=f"{latest_cycle} cycles")
with col3:
    if rul_pred is not None:
        st.metric(label="Predicted RUL", value=f"{rul_pred} cycles")
    else:
        st.metric(label="Predicted RUL", value="N/A")
with col4:
    if health_status == "Healthy":
        st.success(f"Status: {health_status}")
    elif health_status == "Warning":
        st.warning(f"Status: {health_status}")
    else:
        st.error(f"Status: {health_status}")

st.caption(f"**Action Recommended:** {urgency}")
st.markdown("---")

# Sensor Degradation Charts
st.subheader("Sensor Telemetry & Thermal/Pressure Degradation")
sensor_cols = [c for c in engine_data.columns if "sensor" in c]

col_left, col_right = st.columns(2)

with col_left:
    s_choice_1 = st.selectbox(
        "Primary Sensor Trace:", sensor_cols, index=sensor_cols.index("sensor_2") if "sensor_2" in sensor_cols else 0
    )
    fig1 = px.line(
        engine_data,
        x="cycle",
        y=s_choice_1,
        title=f"{s_choice_1} vs Operational Cycles",
        markers=True,
    )
    fig1.update_traces(line_color="#00bcd4")
    st.plotly_chart(fig1, use_container_width=True)

with col_right:
    s_choice_2 = st.selectbox(
        "Secondary Sensor Trace:", sensor_cols, index=sensor_cols.index("sensor_4") if "sensor_4" in sensor_cols else 1
    )
    fig2 = px.line(
        engine_data,
        x="cycle",
        y=s_choice_2,
        title=f"{s_choice_2} vs Operational Cycles",
        markers=True,
    )
    fig2.update_traces(line_color="#ff7043")
    st.plotly_chart(fig2, use_container_width=True)

# Raw Telemetry View
with st.expander("View Raw Telemetry Log"):
    st.dataframe(engine_data.tail(20), use_container_width=True)