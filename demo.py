from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    FEATURE_COLS,
    TARGET_COL,
    build_features,
    chronological_split,
    load_raw_csv,
)


def resolve_csv_path(csv_file: str | Path | None = None) -> Path:
    if csv_file is not None:
        path = Path(csv_file)
        if path.exists():
            return path
        root_candidate = PROJECT_ROOT / path
        if root_candidate.exists():
            return root_candidate
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    for candidate in (
        PROJECT_ROOT / "adana_seyhan_raw.csv",
        PROJECT_ROOT / "data" / "adana_seyhan_raw.csv",
    ):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"adana_seyhan_raw.csv not found in {PROJECT_ROOT}")


def run_demo(
    csv_file: str | Path | None = None,
    model_path: str | Path = "models/best_pm10_model.joblib",
    metrics_path: str | Path = "models/metrics.json",
    sample_rows: int = 5,
) -> None:
    resolved_model = Path(model_path)
    if not resolved_model.is_absolute():
        resolved_model = PROJECT_ROOT / resolved_model
    if not resolved_model.exists():
        raise FileNotFoundError(
            f"Saved model not found: {resolved_model}. Run src/train.py first."
        )

    bundle = joblib.load(resolved_model)
    model = bundle["model"]
    model_name = bundle.get("model_name", type(model).__name__)
    feature_cols = bundle.get("feature_cols", FEATURE_COLS)
    target_col = bundle.get("target_col", TARGET_COL)

    csv_path = resolve_csv_path(csv_file)
    raw_df = load_raw_csv(csv_path)
    featured_df = build_features(raw_df)
    _, test_df = chronological_split(featured_df)

    x_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=float)
    preds = model.predict(x_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    print(f"Loaded model : {model_name} ({resolved_model.name})")
    print(f"Source CSV   : {csv_path.name}")
    print(f"Test rows    : {len(test_df)}")
    print(f"Test RMSE    : {rmse:.4f}")
    print(f"Test MAE     : {mae:.4f}")
    print(f"Test R2      : {r2:.4f}")

    resolved_metrics = Path(metrics_path)
    if not resolved_metrics.is_absolute():
        resolved_metrics = PROJECT_ROOT / resolved_metrics
    if resolved_metrics.exists():
        saved_metrics = json.loads(resolved_metrics.read_text(encoding="utf-8"))
        print(f"Saved best   : {saved_metrics.get('best_model')}")

    n_show = min(sample_rows, len(test_df))
    print(f"\nLast {n_show} test predictions (next-hour PM10):")
    sample_df = test_df[["Timestamp", target_col]].tail(n_show).copy()
    sample_df["Predicted_PM10"] = np.round(preds[-n_show:], 2)
    sample_df["Abs_Error"] = np.round(np.abs(sample_df[target_col] - sample_df["Predicted_PM10"]), 2)
    print(sample_df.to_string(index=False))


if __name__ == "__main__":
    run_demo()