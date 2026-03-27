"""Shared fixtures and markers for the test suite."""
import numpy as np
import pandas as pd
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "network: tests that require internet access (yfinance)")


@pytest.fixture
def sample_ohlcv_raw() -> pd.DataFrame:
    """Uppercase OHLCV DataFrame matching yfinance output format."""
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(100) * 0.5)
    return pd.DataFrame(
        {
            "Open": close + np.random.randn(100) * 0.1,
            "High": close + abs(np.random.randn(100) * 0.5),
            "Low": close - abs(np.random.randn(100) * 0.5),
            "Close": close,
            "Volume": np.random.randint(1_000_000, 10_000_000, 100).astype(float),
        },
        index=dates,
    )


@pytest.fixture
def sample_ohlcv_clean() -> pd.DataFrame:
    """Normalized lowercase OHLCV DataFrame ready for modeling."""
    dates = pd.date_range("2023-01-01", periods=200, freq="B")
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(200) * 0.5)
    df = pd.DataFrame(
        {
            "open": close + np.random.randn(200) * 0.1,
            "high": close + abs(np.random.randn(200) * 0.5),
            "low": close - abs(np.random.randn(200) * 0.5),
            "close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, 200).astype(float),
        },
        index=dates,
    )
    df.index.name = "date"
    return df
