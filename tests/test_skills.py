"""Unit tests for skills modules — no network, fully deterministic."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skills.data_skills import validate_raw_data
from skills.cleaning_skills import (
    detect_quality_issues,
    fix_missing_values,
    normalize_schema,
    remove_duplicates,
    compute_quality_score,
)
from skills.modeling_skills import (
    engineer_features,
    prepare_target,
    compute_metrics,
)


class TestDataSkills:
    def test_validate_raw_data_clean(self, sample_ohlcv_raw):
        result = validate_raw_data(sample_ohlcv_raw, "TEST")
        assert result["valid"] is True
        assert result["n_rows"] == 100

    def test_validate_raw_data_with_nulls(self, sample_ohlcv_raw):
        sample_ohlcv_raw.iloc[5, 0] = np.nan
        result = validate_raw_data(sample_ohlcv_raw, "TEST")
        assert result["has_nulls"]


class TestCleaningSkills:
    def test_detect_quality_issues_clean(self, sample_ohlcv_raw):
        issues = detect_quality_issues(sample_ohlcv_raw)
        assert issues["duplicates"] == 0

    def test_fix_missing_values(self, sample_ohlcv_raw):
        sample_ohlcv_raw.iloc[5, 0] = np.nan
        df, n_fixed = fix_missing_values(sample_ohlcv_raw)
        assert n_fixed >= 1
        assert df.isnull().sum().sum() == 0

    def test_remove_duplicates(self, sample_ohlcv_raw):
        dup = pd.concat([sample_ohlcv_raw, sample_ohlcv_raw.iloc[:3]])
        df, n_removed = remove_duplicates(dup)
        assert n_removed == 3

    def test_normalize_schema(self, sample_ohlcv_raw):
        df = normalize_schema(sample_ohlcv_raw)
        assert all(c == c.lower() for c in df.columns)
        assert df.index.name == "date"

    def test_quality_score_perfect(self, sample_ohlcv_raw):
        issues = detect_quality_issues(sample_ohlcv_raw)
        score = compute_quality_score(sample_ohlcv_raw, issues)
        assert score >= 90


class TestModelingSkills:
    def test_engineer_features(self, sample_ohlcv_clean):
        features = engineer_features(sample_ohlcv_clean)
        assert "rsi_14" in features.columns
        assert "macd_signal" in features.columns
        assert len(features) == len(sample_ohlcv_clean)

    def test_prepare_target(self, sample_ohlcv_clean):
        target = prepare_target(sample_ohlcv_clean)
        assert set(target.dropna().unique()).issubset({0, 1})

    def test_compute_metrics_returns_all_keys(self):
        dates = pd.date_range("2023-01-01", periods=50, freq="B")
        backtest = pd.DataFrame(
            {
                "strategy_return": np.random.randn(50) * 0.01,
                "bh_return": np.random.randn(50) * 0.01,
                "strategy_equity": (1 + np.random.randn(50) * 0.01).cumprod(),
                "bh_equity": (1 + np.random.randn(50) * 0.01).cumprod(),
                "signal": np.random.choice([0, 1], 50),
            },
            index=dates,
        )
        metrics = compute_metrics(backtest)
        assert "sharpe_ratio" in metrics
        assert "max_drawdown" in metrics
        assert "win_rate" in metrics
