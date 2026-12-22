<<<<<<< HEAD
<<<<<<< HEAD
# ENG345-PM10-Forecasting
=======
=======
>>>>>>> b81aedc5a41d92a7778d72ead76bc312e6e706f1
﻿# Hourly PM10 Forecasting in Adana-Seyhan (ENG345)

End-to-end machine learning pipeline for next-hour PM10 forecasting using Adana-Seyhan hourly telemetry, refactored from exploratory notebooks into modular scripts.

## Project Structure
- src/preprocess.py: CSV loading, header normalization, numeric parsing, feature engineering
- src/train.py: chronological split, baseline/tuned model training, metrics and model export
- demo.py: inference and verification script using models/best_pm10_model.joblib
- models/metrics.json: evaluation metrics across candidate models
- figures/: EDA and diagnostic visualizations
- archive/: legacy preprocessed CSV files kept for reference

## Setup
1. Create environment: python -m venv ml_env
2. Install dependencies: .\ml_env\Scripts\pip.exe install -r requirements.txt

## Run
1. .\ml_env\Scripts\python.exe src\preprocess.py
2. .\ml_env\Scripts\python.exe src\train.py
3. .\ml_env\Scripts\python.exe demo.py

## Results (1,505 chronological test rows)
- ridge_baseline: RMSE 100.0624, MAE 19.6916, R2 -0.1668
- rf_baseline: RMSE 91.5188, MAE 14.0317, R2 0.0239
- xgb_tuned_15f (best): RMSE 90.3069, MAE 12.6749, R2 0.0496
<<<<<<< HEAD
>>>>>>> b81aedc (Initial ENG345 PM10 forecasting pipeline and README)
=======
>>>>>>> b81aedc5a41d92a7778d72ead76bc312e6e706f1
