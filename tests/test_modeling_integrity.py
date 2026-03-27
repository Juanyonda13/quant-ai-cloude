"""Tests for modeling integrity — target construction, backtest temporal
alignment, and metrics correctness.

These tests are fully offline and deterministic (no network, no yfinance).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skills.cleaning_skills import fix_missing_values
from skills.modeling_skills import (
    engineer_features,
    prepare_target,
    train_model,
    run_backtest,
    compute_metrics,
)


# ── Target Construction ─────────────────────────────────────────


class TestTargetConstruction:
    def test_last_row_is_nan_not_zero(self, sample_ohlcv_clean):
        """Critical: the last row has no forward return and must be NaN, not 0."""
        target = prepare_target(sample_ohlcv_clean, horizon=1)
        assert pd.isna(target.iloc[-1]), "Last row should be NaN (no forward return)"

    def test_target_only_contains_0_1_nan(self, sample_ohlcv_clean):
        target = prepare_target(sample_ohlcv_clean)
        valid_values = set(target.dropna().unique())
        assert valid_values.issubset({0, 1}), f"Unexpected values: {valid_values}"

    def test_target_length_matches_input(self, sample_ohlcv_clean):
        target = prepare_target(sample_ohlcv_clean)
        assert len(target) == len(sample_ohlcv_clean)

    def test_target_class_balance_is_reasonable(self, sample_ohlcv_clean):
        """With random walk data, expect ~50/50 class balance."""
        target = prepare_target(sample_ohlcv_clean)
        pct_up = target.dropna().mean()
        assert 0.3 < pct_up < 0.7, f"Extreme class imbalance: {pct_up:.2%}"


# ── Walk-Forward Backtest ────────────────────────────────────────


class TestWalkForwardBacktest:
    def test_backtest_uses_out_of_sample_only(self, sample_ohlcv_clean):
        """Backtest signals should cover less than full dataset (OOS only)."""
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)

        assert len(backtest) < len(sample_ohlcv_clean)

    def test_backtest_has_required_columns(self, sample_ohlcv_clean):
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)

        required = {"close", "signal", "signal_proba", "fwd_return",
                     "strategy_return", "bh_return", "strategy_equity", "bh_equity"}
        assert required.issubset(set(backtest.columns))

    def test_signals_are_binary(self, sample_ohlcv_clean):
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)

        assert set(backtest["signal"].unique()).issubset({0, 1})

    def test_temporal_alignment_signal_applied_to_forward_return(self, sample_ohlcv_clean):
        """CRITICAL: signal[t] must multiply fwd_return[t] = close[t+1]/close[t] - 1.

        If signal[t] were applied to daily_return[t] (past return t-1→t),
        it would be a temporal misalignment — the decision at time t would be
        applied to a return that already occurred before the decision was made.

        Correct flow:
          1. At close of day t, observe features → generate signal[t]
          2. If signal[t]=1, enter long position at close[t]
          3. Exit at close[t+1], capturing fwd_return[t] = close[t+1]/close[t] - 1
        """
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)

        # fwd_return[t] should equal close[t+1]/close[t] - 1
        close = backtest["close"]
        expected_fwd = close.pct_change().shift(-1).fillna(0)

        pd.testing.assert_series_equal(
            backtest["fwd_return"], expected_fwd,
            check_names=False, atol=1e-10,
        )

        # strategy_return[t] must equal signal[t] * fwd_return[t]
        expected_strat = backtest["signal"] * backtest["fwd_return"]
        pd.testing.assert_series_equal(
            backtest["strategy_return"], expected_strat,
            check_names=False, atol=1e-10,
        )

    def test_no_lookahead_in_equity_curve(self, sample_ohlcv_clean):
        """Last row has no t+1 close, so fwd_return and strategy_return should be 0."""
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)

        assert backtest["fwd_return"].iloc[-1] == 0.0
        assert backtest["strategy_return"].iloc[-1] == 0.0


# ── Metrics ──────────────────────────────────────────────────────


class TestMetrics:
    def test_all_keys_present(self, sample_ohlcv_clean):
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)
        metrics = compute_metrics(backtest)

        expected_keys = {
            "sharpe_ratio", "sortino_ratio", "max_drawdown",
            "calmar_ratio", "win_rate", "total_return",
            "buy_and_hold_return", "alpha",
        }
        assert expected_keys == set(metrics.keys())

    def test_max_drawdown_is_negative_or_zero(self, sample_ohlcv_clean):
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)
        metrics = compute_metrics(backtest)

        assert metrics["max_drawdown"] <= 0

    def test_alpha_is_strategy_minus_buyhold(self, sample_ohlcv_clean):
        """Alpha must equal total_return - buy_and_hold_return."""
        features = engineer_features(sample_ohlcv_clean)
        target = prepare_target(sample_ohlcv_clean)
        model, _, _ = train_model(features, target)
        backtest = run_backtest(sample_ohlcv_clean, features, model)
        metrics = compute_metrics(backtest)

        assert abs(metrics["alpha"] - (metrics["total_return"] - metrics["buy_and_hold_return"])) < 2e-4


# ── Cleaning Case Sensitivity ────────────────────────────────────


class TestCleaningCaseSensitivity:
    def test_fix_missing_works_on_lowercase_cols(self):
        dates = pd.date_range("2023-01-01", periods=10, freq="B")
        df = pd.DataFrame(
            {"open": [1.0]*10, "high": [2.0]*10, "low": [0.5]*10,
             "close": [1.5]*10, "volume": [100.0]*10},
            index=dates,
        )
        df.iloc[3, 0] = np.nan
        df.iloc[5, 4] = np.nan

        fixed, n_fixed = fix_missing_values(df)
        assert n_fixed == 2
        assert fixed.isnull().sum().sum() == 0

    def test_fix_missing_works_on_uppercase_cols(self):
        dates = pd.date_range("2023-01-01", periods=10, freq="B")
        df = pd.DataFrame(
            {"Open": [1.0]*10, "High": [2.0]*10, "Low": [0.5]*10,
             "Close": [1.5]*10, "Volume": [100.0]*10},
            index=dates,
        )
        df.iloc[3, 0] = np.nan

        fixed, n_fixed = fix_missing_values(df)
        assert n_fixed == 1
        assert fixed.isnull().sum().sum() == 0
