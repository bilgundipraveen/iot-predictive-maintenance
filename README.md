# Industrial Predictive Maintenance

An end-to-end predictive maintenance prototype that estimates the **Remaining Useful Life (RUL)** of aircraft turbofan engines using the NASA C-MAPSS FD001 dataset. It combines a data-processing and machine-learning pipeline, an XGBoost regression model, a FastAPI prediction service, and a Streamlit fleet-monitoring dashboard.

> **Important:** This is a research and demonstration prototype built with historical NASA C-MAPSS data. It is not connected to live industrial equipment. Its predictions and health categories must not be used as the sole basis for real-world maintenance or safety decisions.

## Project overview

The project estimates how many operating cycles remain before an engine reaches its end-of-life condition. It supports:

- Training an XGBoost regression model on engine run-to-failure histories.
- Predicting RUL for one engine from its telemetry history.
- Predicting RUL for multiple engines in a fleet request.
- Classifying predictions into prototype Healthy, Warning, and Critical categories.
- Viewing fleet health, maintenance priorities, engine telemetry, and sensor trends in a Streamlit dashboard.
- Exporting fleet predictions and selected-engine telemetry as CSV files.

## Architecture

```text
NASA C-MAPSS FD001 data
          |
          v
Data preprocessing
  - validation
  - RUL target calculation
  - sensor/settings selection
          |
          v
Feature engineering
  - rolling means (5 and 20 cycles)
  - rolling standard deviations (5 and 20 cycles)
  - 5-cycle lag differences
          |
          v
XGBoost regression model
          |
          +--------------------------+
          |                          |
          v                          v
      FastAPI                  Saved model artifacts
  /predict_rul                 xgboost_rul_model.json
  /predict_fleet               feature_columns.pkl
          |
          v
  Streamlit dashboard
  - fleet overview and health distribution
  - maintenance priority list
  - engine RUL assessment
  - sensor analytics and telemetry
```

## Dataset

This project uses the **NASA C-MAPSS FD001** turbofan engine degradation dataset.

Expected files in `data/`:

| File | Purpose |
|---|---|
| `train_FD001.txt` | Run-to-failure training telemetry used to calculate training RUL labels |
| `test_FD001.txt` | Test telemetry used for final-cycle RUL evaluation and dashboard demonstrations |
| `RUL_FD001.txt` | Ground-truth RUL values corresponding to the test engines |

The raw telemetry contains engine ID, operating cycle, three operational settings, and 21 sensor measurements. The preprocessing pipeline removes the three settings and seven predefined low-variance sensors, retaining 14 sensor columns.

Dataset source: [NASA Prognostics Center of Excellence — Data Sets](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)

Please review and follow the dataset provider's terms and citation requirements when redistributing the data.

## Machine-learning approach

### 1. Preprocessing

`src/data_preprocessing.py`:

- Loads and validates the FD001 training data.
- Checks for missing, non-numeric, non-finite, duplicate, or invalid engine-cycle records.
- Calculates RUL per engine as the engine's maximum observed training cycle minus the current cycle.
- Applies a piecewise RUL cap of 125 cycles.
- Removes operational settings and the predefined inactive sensors.

### 2. Feature engineering

`src/feature_engineering.py` creates features independently for each engine so rolling calculations do not mix readings from different engines.

For each of the 14 retained sensors, it generates:

- Rolling mean over 5 cycles.
- Rolling mean over 20 cycles.
- Rolling standard deviation over 5 cycles.
- Rolling standard deviation over 20 cycles.
- Difference from the reading 5 cycles earlier.

This produces **84 model input features**: 14 raw sensor readings, 56 rolling statistics, and 14 lag-difference features.

### 3. Model training

`src/train.py` trains an `XGBRegressor` using an engine-level 80/20 training-validation split. The split and model random state use seed 42.

Current model configuration:

| Parameter | Value |
|---|---:|
| Estimators | 150 |
| Maximum depth | 5 |
| Learning rate | 0.05 |
| Subsample | 0.8 |
| Column sample by tree | 0.8 |
| Random state | 42 |
| Tree method | `hist` |

The training script reports metrics for all-cycle validation and a simulated censored-history validation scenario.

### 4. Model evaluation

`src/evaluate.py` evaluates the model on the FD001 test engines using `RUL_FD001.txt` as ground truth. It creates features using the same feature-engineering function, selects the latest available cycle for each test engine, caps actual RUL at 125 cycles, and reports RMSE and MAE.

Previously recorded test results from this project:

| Metric | Result |
|---|---:|
| RMSE | 17.77 cycles |
| MAE | 12.66 cycles |

These are previously recorded project results, not metrics recalculated when the dashboard starts. Re-run the evaluation script to reproduce them in your environment.

## Application features

### FastAPI backend

`src/api.py` exposes:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | API and model status |
| `POST` | `/predict_rul` | Predict RUL for one engine's telemetry history |
| `POST` | `/predict_fleet` | Predict RUL for all engines represented in a telemetry batch |

The API loads the saved XGBoost model and feature-column schema when the application starts. Each engine's history is processed independently before prediction.

The current API requires at least 20 telemetry records per engine. It validates engine IDs, cycle numbers, required sensor readings, duplicate cycles, and numeric values.

Interactive API documentation is available at `/docs` while the API is running.

### Streamlit dashboard

`src/dashboard.py` provides:

- Fleet overview: engine count, telemetry record count, active sensors, and selected-engine cycles.
- Fleet health distribution: Healthy, Warning, and Critical counts and percentages.
- Maintenance priority table: engines sorted by predicted RUL, lowest first.
- Health-status filter and fleet prediction CSV export.
- Selected-engine RUL prediction and health assessment.
- RUL gauge and prototype classification thresholds.
- Sensor summary, sensor trend charts, and sensor correlation analysis.
- Telemetry log with CSV export.
- Model configuration, API response, and recorded evaluation metrics.

The dashboard uses the historical FD001 test telemetry. It is a demonstration interface, not a live sensor monitoring system.

## Health classification

The application uses the following prototype thresholds:

| Predicted RUL | Category | Prototype recommendation |
|---|---|---|
| More than 75 cycles | Healthy | Standard operational monitoring |
| More than 25 and up to 75 cycles | Warning | Schedule maintenance inspection |
| 25 cycles or fewer | Critical | Arrange immediate maintenance assessment and follow site safety procedures |

These thresholds are application rules for demonstration. They have not been validated as industrial maintenance or safety limits.

## Repository structure

```text
iot-predictive-maintenance/
├── data/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
├── models/
│   ├── xgboost_rul_model.json
│   └── feature_columns.pkl
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── dashboard.py
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── feature_engineering.py
│   └── train.py
├── generate_api_request.py
├── test_fleet_api.py
├── project_structure.txt
├── requirements.txt
└── README.md
```

Generated folders such as `__pycache__/` and the local virtual environment should not be committed.

## Setup

### Requirements

- Python 3.10 or newer is recommended.
- pip
- The dataset files listed above.
- The trained model artifacts, or the ability to train the model locally.

### 1. Clone the repository

```bash
git clone https://github.com/bilgundipraveen/iot-predictive-maintenance.git
cd iot-predictive-maintenance
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

Install the packages listed in the repository:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current source code also imports Streamlit, Plotly, and Requests. If they are not already listed in `requirements.txt`, install them with:

```bash
pip install streamlit plotly requests
```

Keep the dependency file in sync with the packages actually used by the application.

## Run the project

Run commands from the repository root directory.

### 1. Preprocess the training data

```bash
python -m src.data_preprocessing
```

### 2. Generate engineered features

```bash
python -m src.feature_engineering
```

### 3. Train the model

```bash
python -m src.train
```

This creates or updates:

- `models/xgboost_rul_model.json`
- `models/feature_columns.pkl`

### 4. Evaluate the model

```bash
python -m src.evaluate
```

The evaluation requires `data/test_FD001.txt`, `data/RUL_FD001.txt`, and the saved model artifacts.

### 5. Start the FastAPI backend

Open a terminal at the repository root:

```bash
uvicorn src.api:app --reload
```

Useful local URLs:

- API health check: `http://127.0.0.1:8000/`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

### 6. Start the Streamlit dashboard

Open a second terminal, activate the same virtual environment, and run:

```bash
python -m streamlit run src/dashboard.py
```

The dashboard normally opens at `http://localhost:8501`. Keep the FastAPI terminal running while using the dashboard.

The dashboard's default individual prediction endpoint is `http://127.0.0.1:8000/predict_rul`. The fleet endpoint is derived from that base path as `/predict_fleet`.

## Test the fleet API

With FastAPI running, open another terminal at the repository root and run:

```bash
python test_fleet_api.py
```

The script reads `data/test_FD001.txt`, removes the inactive sensors and settings, sends the telemetry to `/predict_fleet`, and prints fleet predictions and maintenance priorities.

For an individual-engine example payload:

```bash
python generate_api_request.py
```

This script prints a JSON request payload for the first 20 available records of Engine 1. It does not send the request automatically.

## Limitations and responsible use

- The project uses a historical benchmark dataset, not live IoT devices or streaming telemetry.
- The model estimates RUL from the available sensor history; predictions are not guarantees of actual remaining operating life.
- Health categories are based on prototype thresholds and are not certified maintenance rules.
- The reported evaluation metrics depend on the dataset, model artifacts, feature schema, and software environment.
- Do not use this prototype as the sole basis for real-world maintenance, operational, or safety decisions.

## Future improvements

Potential next steps include:

- Automated unit and API integration tests.
- Reproducible environment and dependency pinning.
- Experiment tracking and model-version metadata.
- Monitoring for prediction drift and input-data quality.
- Authentication, request limits, and deployment configuration for a public API.
- Public deployment of the dashboard and API with HTTPS.

## Author

**Praveen A Bilgundi**

B.E. — Artificial Intelligence and Machine Learning

GitHub: [bilgundipraveen](https://github.com/bilgundipraveen)

---

If you use or adapt this project, please cite the NASA C-MAPSS dataset source and respect its usage terms.
