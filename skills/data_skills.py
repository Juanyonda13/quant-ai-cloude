"""
Skills for Agent 1 — Data Extraction.

Pure functions that handle yfinance interaction, raw data validation,
and persistent storage.  Each function is stateless; the agent manages
the working DataFrame in memory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import RAW_DATA_PATH


def fetch_market_data(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance."""
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        progress=False,
        auto_adjust=True,
    )
    if df.empty:
        raise ValueError(f"No data returned for {ticker} ({start_date} → {end_date})")

    # yfinance sometimes returns MultiIndex columns for single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    return df


def validate_raw_data(df: pd.DataFrame, ticker: str) -> dict:
    """Validate that the raw DataFrame meets minimum expectations."""
    required_cols = {"Open", "High", "Low", "Close", "Volume"}
    actual_cols = set(df.columns)
    missing_cols = required_cols - actual_cols

    issues: list[str] = []
    if missing_cols:
        issues.append(f"Missing columns: {missing_cols}")
    if df.isnull().any().any():
        null_counts = df.isnull().sum().to_dict()
        non_zero = {k: v for k, v in null_counts.items() if v > 0}
        issues.append(f"Null values found: {non_zero}")
    if df.index.duplicated().any():
        issues.append(f"Duplicated dates: {int(df.index.duplicated().sum())}")
    if (df[["Open", "High", "Low", "Close"]] < 0).any().any():
        issues.append("Negative prices detected")

    return {
        "ticker": ticker,
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": list(df.columns),
        "date_start": str(df.index.min().date()),
        "date_end": str(df.index.max().date()),
        "has_nulls": bool(df.isnull().any().any()),
        "issues": issues,
        "valid": len(issues) == 0 or all("Null" in i for i in issues),
    }


def save_raw_data(df: pd.DataFrame, ticker: str, run_id: str) -> tuple[str, str]:
    """Persist raw data as parquet.  Returns (file_path, md5_checksum)."""
    RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)
    filename = f"{ticker}_{run_id}_raw.parquet"
    path = RAW_DATA_PATH / filename
    df.to_parquet(path, engine="pyarrow")

    checksum = hashlib.md5(path.read_bytes()).hexdigest()

    # Sidecar metadata for traceability
    meta = {
        "ticker": ticker,
        "run_id": run_id,
        "rows": len(df),
        "checksum": checksum,
        "date_range": {
            "start": str(df.index.min().date()),
            "end": str(df.index.max().date()),
        },
    }
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    return str(path), checksum
