
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.preprocess import (
        FEATURE_COLS,
        TARGET_COL,
        build_features,
        chronological_split,
        load_raw_csv,
    )
except ModuleNotFoundError:
    from preprocess import (
        FEATURE_COLS,
        TARGET_COL,
        build_features,
        chronological_split,
        load_raw_csv,
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_candidate_models() -> dict[str, Any]:
    return {
        "ridge_baseline": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "rf_baseline": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "xgb_tuned_15f": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        ),
    }


def resolve_csv_path(csv_file: str | Path | None = None) -> Path:
    if csv_file is not None:
        p = Path(csv_file)
        if p.exists():
            return p
        p_root = PROJECT_ROOT / p
        if p_root.exists():
            return p_root
        raise FileNotFoundError(f"CSV not found: {csv_file}")

    for candidate in (
        PROJECT_ROOT / "adana_seyhan_raw.csv",
        PROJECT_ROOT / "data" / "adana_seyhan_raw.csv",
    ):
        if candidate.exists():
            return candidate

    matches = sorted(PROJECT_ROOT.glob("*.csv"))
    non_preprocessed = [m for m in matches if "preprocessed" not in m.name.lower()]
    if non_preprocessed:
        return non_preprocessed[0]

    raise FileNotFoundError(f"No raw CSV found in {PROJECT_ROOT}")


def train_and_save(csv_file: str | Path | None = None, models_dir: str | Path = "models") -> dict[str, Any]:
    csv_path = resolve_csv_path(csv_file)
    raw_df = load_raw_csv(csv_path)
    featured_df = build_features(raw_df)
    train_df, test_df = chronological_split(featured_df)

    x_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    x_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    candidates = build_candidate_models()
    metrics: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Any] = {}

    for name, model in candidates.items():
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        metrics[name] = evaluate_predictions(y_test, preds)
        fitted_models[name] = model

    best_name = min(metrics, key=lambda k: metrics[k]["rmse"])
    out_dir = Path(models_dir) if Path(models_dir).is_absolute() else PROJECT_ROOT / models_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model_name": best_name,
        "model": fitted_models[best_name],
        "feature_cols": list(FEATURE_COLS),
        "target_col": TARGET_COL,
        "source_file": csv_path.name,
    }
    joblib.dump(bundle, out_dir / "best_pm10_model.joblib")

    summary = {
        "best_model": best_name,
        "source_file": csv_path.name,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_and_save()
    print(f"Source CSV: {result['source_file']} | Best model: {result['best_model']}")
    print(json.dumps(result["metrics"], indent=2))