# ENG345 - MACHINE LEARNING FOR ENGINEERS TERM PROJECT
# HOURLY PM10 FORECASTING IN ADANA-SEYHAN

## STUDENT: ESMANUR TARLACI
## INSTRUCTOR: GOKHAN CELIK


An end-to-end machine learning pipeline for next-hour PM10 concentration forecasting using hourly air quality telemetry from the Adana-Seyhan monitoring station (National Air Quality Monitoring Network). The project transitions from exploratory notebooks into a reproducible, modular Python workflow.

## Project Structure

```text
ENG345-PM10-Forecasting/
├── src/
│   ├── preprocess.py          # CSV loading, header normalization, numeric parsing, feature engineering
│   └── train.py               # Chronological split, baseline/tuned training, metric & model export
├── figures/                   # EDA, PCA/baseline, results, and diagnostic plots
├── models/
│   └── metrics.json           # Evaluation metrics across candidate models (RMSE, MAE, R2)
├── 01_exploration_and_baseline.ipynb
├── 02_preprocessing.ipynb
├── 03_modeling.ipynb
├── demo.py                    # Live inference and verification script
├── requirements.txt           # Python package dependencies
├── .gitignore                 # Excludes virtual env, raw data, archive, and large artifacts
└── README.md
```
    Note: The virtual environment (ml_env/), raw CSV files, archive/, and serialized model binary (models/best_pm10_model.joblib) are excluded from version control via .gitignore.

## Data & Download Instructions

The dataset consists of hourly ambient air quality telemetry for the Adana-Seyhan station obtained from the Turkish National Air Quality Monitoring Network (Ulusal Hava Kalitesi İzleme Ağı).

1. Download the station hourly dataset (.csv format) from the official monitoring portal.

2. Place the raw CSV file in the project root as adana_seyhan_raw.csv (or under data/raw/ if configured in src/preprocess.py).

3. Ensure column headers and numeric formats match the expectations of src/preprocess.py.


## Dependencies & Setup Instructions
- Python: 3.9 or higher recommended.
- Core packages (listed in requirements.txt): pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, and joblib.

Windows (PowerShell)

PowerShell

git clone [https://github.com/esmanurtrlc007/ENG345-PM10-Forecasting.git](https://github.com/esmanurtrlc007/ENG345-PM10-Forecasting.git)

cd ENG345-PM10-Forecasting

python -m venv ml_env

.\ml_env\Scripts\pip.exe install -r requirements.txt


## How to Run the Code
Run the modular pipeline in the following order:

1. Preprocess the raw data & engineer features:

PowerShell

.\ml_env\Scripts\python.exe src\preprocess.py

2. Train models (chronological split) & export best model and metrics:

PowerShell

.\ml_env\Scripts\python.exe src\train.py

3. Run the live demo / inference verification:

PowerShell

.\ml_env\Scripts\python.exe demo.py


## Model Results (1,458 Chronological Test Rows)

| Model | RMSE (µg/m³) | MAE (µg/m³) | R² |
| :--- | :---: | :---: | :---: |
| `ridge_baseline` | 18.8614 | 8.8444 | 0.6542 |
| `rf_baseline` | 15.9608 | 7.2503 | 0.7524 |
| **`xgb_tuned_15f` (best)** | **15.5818** | **6.7848** | **0.7640** |
