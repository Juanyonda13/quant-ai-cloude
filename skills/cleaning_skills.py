"""
Skills for Agent 2 — Data Cleaning & Standardization.

Stateless functions that transform raw DataFrames into clean,
schema-consistent data ready for modeling.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CLEAN_DATA_PATH,
    MAX_MISSING_PCT,
    OUTLIER_STD_THRESHOLD,
)


def load_raw_data(raw_path: str) -> pd.DataFrame:
    """Load a raw parquet file into a DataFrame."""
    df = pd.read_parquet(raw_path, engine="pyarrow")
    return df


def detect_quality_issues(df: pd.DataFrame) -> dict:
    """Scan for missing values, duplicates, and statistical outliers."""
    n = len(df)

    # Missing values
    nulls = df.isnull().sum().to_dict()
    null_pct = {k: round(v / n * 100, 2) for k, v in nulls.items() if v > 0}

    # Duplicate index entries
    dup_count = int(df.index.duplicated().sum())

    # Outliers per numeric column (|z-score| > threshold)
    outliers: dict[str, int] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].dropna()
        if series.std() == 0:
            continue
        z = np.abs((series - series.mean()) / series.std())
        n_outliers = int((z > OUTLIER_STD_THRESHOLD).sum())
        if n_outliers > 0:
            outliers[col] = n_outliers

    # High-missing warning
    warnings: list[str] = []
    for col, pct in null_pct.items():
        if pct > MAX_MISSING_PCT:
            warnings.append(f"{col} has {pct}% missing (threshold: {MAX_MISSING_PCT}%)")

    return {
        "missing_values": {k: v for k, v in nulls.items() if v > 0},
        "missing_pct": null_pct,
        "duplicates": dup_count,
        "outliers": outliers,
        "warnings": warnings,
        "total_rows": n,
    }


def fix_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Impute missing values: forward-fill for prices, interpolate for volume."""
    n_before = int(df.isnull().sum().sum())

    price_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
    if price_cols:
        df[price_cols] = df[price_cols].ffill().bfill()

    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].interpolate(method="linear").ffill().bfill()

    # Catch any remaining
    df = df.ffill().bfill()

    n_after = int(df.isnull().sum().sum())
    return df, n_before - n_after


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop duplicate index entries, keeping the first."""
    n_before = len(df)
    df = df[~df.index.duplicated(keep="first")]
    return df, n_before - len(df)


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase, ensure proper dtypes and index."""
    df.columns = [c.lower().strip() for c in df.columns]

    # Ensure DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df.index.name = "date"

    # Force float64 for OHLCV
    float_cols = ["open", "high", "low", "close", "volume"]
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(np.float64)

    # Sort by date ascending
    df = df.sort_index()

    return df


def detect_outliers(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return dates of outlier observations per column."""
    result: dict[str, list[str]] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].dropna()
        if series.std() == 0:
            continue
        z = np.abs((series - series.mean()) / series.std())
        outlier_dates = series.index[z > OUTLIER_STD_THRESHOLD]
        if len(outlier_dates) > 0:
            result[col] = [str(d.date()) for d in outlier_dates]
    return result


def compute_quality_score(df: pd.DataFrame, issues: dict) -> float:
    """Score 0-100 based on completeness, consistency, and accuracy."""
    score = 100.0

    # Penalize missing data
    total_cells = df.shape[0] * df.shape[1]
    if total_cells > 0:
        missing_pct = df.isnull().sum().sum() / total_cells * 100
        score -= min(missing_pct * 5, 30)

    # Penalize duplicates
    if issues.get("duplicates", 0) > 0:
        score -= min(issues["duplicates"] * 2, 15)

    # Penalize outliers
    n_outliers = sum(issues.get("outliers", {}).values())
    score -= min(n_outliers * 0.5, 10)

    return round(max(score, 0), 1)


def save_clean_data(df: pd.DataFrame, ticker: str, run_id: str) -> tuple[str, dict]:
    """Persist clean data as parquet with schema info sidecar."""
    CLEAN_DATA_PATH.mkdir(parents=True, exist_ok=True)
    filename = f"{ticker}_{run_id}_clean.parquet"
    path = CLEAN_DATA_PATH / filename
    df.to_parquet(path, engine="pyarrow")

    schema_info = {col: str(dtype) for col, dtype in df.dtypes.items()}

    meta = {
        "ticker": ticker,
        "run_id": run_id,
        "rows": len(df),
        "columns": list(df.columns),
        "schema": schema_info,
        "checksum": hashlib.md5(path.read_bytes()).hexdigest(),
    }
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    return str(path), schema_info
