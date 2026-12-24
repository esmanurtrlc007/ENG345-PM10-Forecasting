from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

CORE_COLS = ["PM10", "CO", "NO2", "NOx", "NO"]
RAW_TARGET_COL = "PM10"
TARGET_COL = "Target_PM10"

FEATURE_COLS = [
    "CO",
    "NO2",
    "NOx",
    "NO",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "PM10_lag1",
    "PM10_lag3",
    "PM10_lag24",
    "PM10_roll6_mean",
    "CO_x_hour_cos",
]

TIMESTAMP_CANDIDATES = {"timestamp", "tarih", "date", "datetime", "tarih/saat", "tarihsaat"}


def _canonical_key(col: object) -> str:
    text = re.sub(r"\(.*?\)", "", str(col)).strip().lower()
    return re.sub(r"[\s_\-]+", "", text)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rename_map: dict[object, str] = {}
    for col in df.columns:
        key = _canonical_key(col)
        if key in TIMESTAMP_CANDIDATES:
            rename_map[col] = "Timestamp"
        elif key == "pm10":
            rename_map[col] = "PM10"
        elif key == "co":
            rename_map[col] = "CO"
        elif key == "no2":
            rename_map[col] = "NO2"
        elif key in {"nox", "nox"}:
            rename_map[col] = "NOx"
        elif key == "no":
            rename_map[col] = "NO"
    return df.rename(columns=rename_map)


def parse_turkish_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.strip()
        .replace({"": np.nan, "-": np.nan, "--": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan})
    )
    has_comma = cleaned.str.contains(",", regex=False, na=False)
    normalized = cleaned.copy()
    normalized.loc[has_comma] = (
        normalized.loc[has_comma]
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(normalized, errors="coerce")


def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    for encoding in ("utf-8-sig", "cp1254", "latin1"):
        try:
            df = pd.read_csv(path, sep=None, engine="python", encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        df = pd.read_csv(path, sep=None, engine="python")

    df = normalize_columns(df)
    if "PM10" not in df.columns:
        for skip in (1, 2):
            candidate = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", skiprows=skip)
            candidate = normalize_columns(candidate)
            if "PM10" in candidate.columns:
                df = candidate
                break

    if "Timestamp" not in df.columns and len(df.columns) > 0:
        df = df.rename(columns={df.columns[0]: "Timestamp"})
    return df


def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(raw_df)
    if "Timestamp" not in df.columns:
        raise KeyError(f"Timestamp column missing. Available: {list(df.columns)}")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", dayfirst=True)
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)

    for col in CORE_COLS:
        if col not in df.columns:
            raise KeyError(f"Missing core column '{col}'. Available: {list(df.columns)}")
        vals = parse_turkish_numeric(df[col])
        df[col] = vals.where(vals >= 0, np.nan)

    # Mask extreme sensor spikes above 600 ug/m3 prior to interpolation and lag creation
    df.loc[df["PM10"] > 600, "PM10"] = np.nan

    # Interpolate only short internal gaps (<= 3 hours) to avoid boundary leakage
    df[CORE_COLS] = df[CORE_COLS].interpolate(method="linear", limit=3, limit_area="inside")

    hour = df["Timestamp"].dt.hour
    dow = df["Timestamp"].dt.dayofweek
    month = df["Timestamp"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    # Autoregressive lags aligned to forecast target t+1
    df["PM10_lag1"] = df[RAW_TARGET_COL]
    df["PM10_lag3"] = df[RAW_TARGET_COL].shift(2)
    df["PM10_lag24"] = df[RAW_TARGET_COL].shift(23)
    df["PM10_roll6_mean"] = df[RAW_TARGET_COL].rolling(window=6, min_periods=6).mean()
    df["CO_x_hour_cos"] = df["CO"] * df["hour_cos"]

    df[TARGET_COL] = df[RAW_TARGET_COL].shift(-1)
    return df.dropna(subset=FEATURE_COLS + [TARGET_COL, RAW_TARGET_COL]).reset_index(drop=True)

    return df.dropna(subset=FEATURE_COLS + [TARGET_COL, RAW_TARGET_COL]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, train_ratio: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * train_ratio)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()