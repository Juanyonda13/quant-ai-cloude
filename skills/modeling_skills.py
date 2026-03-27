"""
Skills for Agent 3 — Quantitative Modeling.

Feature engineering, model training (walk-forward), backtesting,
and performance metrics.  All functions are stateless and operate
on DataFrames passed by the agent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from config import (
    BB_PERIOD,
    BB_STD,
    CV_FOLDS,
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    MOMENTUM_LONG,
    MOMENTUM_SHORT,
    OUTPUT_PATH,
    RANDOM_STATE,
    RISK_FREE_RATE,
    RSI_PERIOD,
    TRADING_DAYS_YEAR,
    VOLATILITY_WINDOW,
    VOLUME_MA_PERIOD,
)


# ── Feature Engineering ────────────────────────────────────────

def _rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Relative Strength Index using Wilder smoothing."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """MACD line and signal line."""
    ema_fast = series.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = series.ewm(span=MACD_SLOW, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=MACD_SIGNAL, adjust=False).mean()
    return macd_line, signal_line


def _bollinger_position(series: pd.Series) -> pd.Series:
    """Where price sits within Bollinger Bands (0 = lower, 1 = upper)."""
    sma = series.rolling(BB_PERIOD).mean()
    std = series.rolling(BB_PERIOD).std()
    upper = sma + BB_STD * std
    lower = sma - BB_STD * std
    width = upper - lower
    return ((series - lower) / width.replace(0, np.nan)).clip(0, 1)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical features from clean OHLCV data."""
    feat = pd.DataFrame(index=df.index)

    close = df["close"]
    volume = df["volume"]

    # Returns
    feat["daily_return"] = close.pct_change()
    feat["log_return"] = np.log(close / close.shift(1))

    # Momentum
    feat["momentum_5d"] = close.pct_change(MOMENTUM_SHORT)
    feat["momentum_21d"] = close.pct_change(MOMENTUM_LONG)

    # Volatility
    feat["volatility_21d"] = feat["daily_return"].rolling(VOLATILITY_WINDOW).std()

    # RSI
    feat["rsi_14"] = _rsi(close)

    # MACD
    macd_line, signal_line = _macd(close)
    feat["macd_signal"] = macd_line - signal_line  # histogram

    # Bollinger Band position
    feat["bb_position"] = _bollinger_position(close)

    # Volume ratio
    feat["volume_ratio"] = volume / volume.rolling(VOLUME_MA_PERIOD).mean()

    # Average True Range (normalized)
    high, low = df["high"], df["low"]
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    feat["atr_pct"] = tr.rolling(14).mean() / close

    return feat


def prepare_target(df: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Binary target: 1 if forward return > 0, else 0.

    Rows without a valid forward return (end of series) are set to NaN
    so they are excluded during training rather than mislabeled as class 0.
    """
    fwd_return = df["close"].pct_change(horizon).shift(-horizon)
    target = pd.Series(np.nan, index=df.index)
    valid = fwd_return.notna()
    target[valid] = (fwd_return[valid] > 0).astype(int)
    return target


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[LogisticRegression, dict, list[str]]:
    """Walk-forward cross-validation with LogisticRegression.

    The final model is trained on all data for feature-importance inspection,
    but backtest signals are generated strictly out-of-sample via run_backtest().

    Returns (fitted_model, cv_results, feature_names).
    """
    # Align and drop NaN
    combined = features.join(target.rename("target")).dropna()
    X = combined.drop(columns=["target"])
    y = combined["target"]
    feature_names = list(X.columns)

    tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
    fold_scores: list[float] = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        scaler = StandardScaler()
        X_train_s = pd.DataFrame(
            scaler.fit_transform(X_train), index=X_train.index, columns=feature_names,
        )
        X_test_s = pd.DataFrame(
            scaler.transform(X_test), index=X_test.index, columns=feature_names,
        )

        model = LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
        )
        model.fit(X_train_s, y_train)
        fold_scores.append(model.score(X_test_s, y_test))

    # Final model on full data (for feature importance only — NOT for backtest)
    final_scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        final_scaler.fit_transform(X), index=X.index, columns=feature_names,
    )
    final_model = LogisticRegression(
        random_state=RANDOM_STATE, max_iter=1000, solver="lbfgs", C=1.0,
    )
    final_model.fit(X_scaled, y)
    final_model._scaler = final_scaler  # type: ignore[attr-defined]

    cv_results = {
        "n_folds": CV_FOLDS,
        "fold_accuracies": [round(s, 4) for s in fold_scores],
        "mean_accuracy": round(float(np.mean(fold_scores)), 4),
        "std_accuracy": round(float(np.std(fold_scores)), 4),
    }
    return final_model, cv_results, feature_names


def run_backtest(
    df: pd.DataFrame,
    features: pd.DataFrame,
    model: LogisticRegression,
) -> pd.DataFrame:
    """Walk-forward backtest using strictly out-of-sample predictions.

    Temporal alignment (critical):
      - At close of day t, we observe features[t] and generate signal[t].
      - signal[t]=1 means "go long from close[t] to close[t+1]".
      - The return captured is fwd_return[t] = close[t+1]/close[t] - 1.
      - No future information is used: features are lagging indicators,
        and each fold trains only on data before the test window.

    For each fold of TimeSeriesSplit, the model is retrained on training data
    and predictions are made only on the unseen test portion.
    """
    combined = features.dropna()

    X = combined
    feature_names = list(X.columns)

    # Target: will close go up from t to t+1?
    fwd_return_raw = df["close"].pct_change().shift(-1)
    target = pd.Series(np.nan, index=df.index)
    valid_target = fwd_return_raw.notna()
    target[valid_target] = (fwd_return_raw[valid_target] > 0).astype(int)

    aligned = X.join(target.rename("target")).dropna()
    X_aligned = aligned[feature_names]
    y_aligned = aligned["target"]

    # Collect out-of-sample predictions via walk-forward
    oos_signals_list: list[pd.Series] = []
    oos_proba_list: list[pd.Series] = []

    tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
    for train_idx, test_idx in tscv.split(X_aligned):
        X_train = X_aligned.iloc[train_idx]
        y_train = y_aligned.iloc[train_idx]
        X_test = X_aligned.iloc[test_idx]

        scaler = StandardScaler()
        X_train_s = pd.DataFrame(
            scaler.fit_transform(X_train), index=X_train.index, columns=feature_names,
        )
        X_test_s = pd.DataFrame(
            scaler.transform(X_test), index=X_test.index, columns=feature_names,
        )

        fold_model = LogisticRegression(
            random_state=RANDOM_STATE, max_iter=1000, solver="lbfgs", C=1.0,
        )
        fold_model.fit(X_train_s, y_train)

        preds = pd.Series(fold_model.predict(X_test_s), index=X_test.index)
        probas = pd.Series(fold_model.predict_proba(X_test_s)[:, 1], index=X_test.index)
        oos_signals_list.append(preds)
        oos_proba_list.append(probas)

    oos_signals = pd.concat(oos_signals_list)
    oos_proba = pd.concat(oos_proba_list)

    # ── Equity curve with correct temporal alignment ────────────
    # signal[t] decides position from close[t] to close[t+1]
    # fwd_return[t] = close[t+1]/close[t] - 1  (the return we capture)
    dates = oos_signals.index
    close = df.loc[dates, "close"]
    fwd_return = close.pct_change().shift(-1).fillna(0)

    strategy_ret = fwd_return * oos_signals
    bh_ret = fwd_return.copy()

    result = pd.DataFrame(
        {
            "close": close,
            "signal": oos_signals,
            "signal_proba": oos_proba,
            "fwd_return": fwd_return,
            "strategy_return": strategy_ret,
            "bh_return": bh_ret,
            "strategy_equity": (1 + strategy_ret).cumprod(),
            "bh_equity": (1 + bh_ret).cumprod(),
        },
        index=dates,
    )
    return result


def compute_metrics(backtest: pd.DataFrame) -> dict:
    """Compute risk-adjusted performance metrics."""
    strat = backtest["strategy_return"]
    bh = backtest["bh_return"]

    def _sharpe(returns: pd.Series) -> float:
        excess = returns.mean() - RISK_FREE_RATE / TRADING_DAYS_YEAR
        if returns.std() == 0:
            return 0.0
        return float(excess / returns.std() * np.sqrt(TRADING_DAYS_YEAR))

    def _sortino(returns: pd.Series) -> float:
        excess = returns.mean() - RISK_FREE_RATE / TRADING_DAYS_YEAR
        downside = returns[returns < 0].std()
        if downside == 0 or np.isnan(downside):
            return 0.0
        return float(excess / downside * np.sqrt(TRADING_DAYS_YEAR))

    def _max_drawdown(equity: pd.Series) -> float:
        peak = equity.cummax()
        dd = (equity - peak) / peak
        return float(dd.min())

    strat_equity = backtest["strategy_equity"]
    total_return = float(strat_equity.iloc[-1] / strat_equity.iloc[0] - 1)
    bh_return = float(backtest["bh_equity"].iloc[-1] / backtest["bh_equity"].iloc[0] - 1)
    mdd = _max_drawdown(strat_equity)

    # Win rate
    trades = strat[strat != 0]
    win_rate = float((trades > 0).sum() / len(trades)) if len(trades) > 0 else 0.0

    sharpe = _sharpe(strat)
    calmar = float(total_return / abs(mdd)) if mdd != 0 else 0.0

    return {
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(_sortino(strat), 4),
        "max_drawdown": round(mdd, 4),
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "total_return": round(total_return, 4),
        "buy_and_hold_return": round(bh_return, 4),
        "alpha": round(total_return - bh_return, 4),
    }


def get_feature_importance(model: LogisticRegression, feature_names: list[str]) -> dict:
    """Extract and rank feature importances from logistic regression coefficients."""
    coefs = model.coef_[0]
    importance = {name: round(float(abs(c)), 4) for name, c in zip(feature_names, coefs)}
    return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))


def save_outputs(
    backtest: pd.DataFrame,
    metrics: dict,
    importance: dict,
    cv_results: dict,
    ticker: str,
    run_id: str,
    narrative: str = "",
) -> tuple[str, str]:
    """Save signals CSV, metrics JSON, and narrative report."""
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    # Signals CSV
    signals_path = OUTPUT_PATH / f"{ticker}_{run_id}_signals.csv"
    backtest.to_csv(signals_path)

    # Full report JSON
    report = {
        "run_id": run_id,
        "ticker": ticker,
        "metrics": metrics,
        "feature_importance": importance,
        "cv_results": cv_results,
        "narrative": narrative,
    }
    report_path = OUTPUT_PATH / f"{ticker}_{run_id}_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))

    return str(signals_path), str(report_path)
