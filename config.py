"""
Centralized configuration for the Quant AI Multi-Agent Pipeline.
All magic numbers and tunable parameters live here.
"""
import os
from pathlib import Path

# ── Project paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "clean"
OUTPUT_PATH = PROJECT_ROOT / "data" / "outputs"
LOG_PATH = PROJECT_ROOT / "logs"

# ── Market data ────────────────────────────────────────────────
TICKER = "SPY"
TICKERS_UNIVERSE = ["SPY", "QQQ", "GLD"]
START_DATE = "2022-01-01"
END_DATE = None  # defaults to today
INTERVAL = "1d"

# ── Claude API ─────────────────────────────────────────────────
ANTHROPIC_MODEL = "claude-opus-4-6"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# ── Modeling ───────────────────────────────────────────────────
LOOKBACK_WINDOW = 21
TRAIN_RATIO = 0.8
CV_FOLDS = 5
RANDOM_STATE = 42
TRADING_DAYS_YEAR = 252
RISK_FREE_RATE = 0.05  # annualized

# ── Technical indicators ───────────────────────────────────────
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BB_PERIOD = 20
BB_STD = 2
VOLUME_MA_PERIOD = 20
MOMENTUM_SHORT = 5
MOMENTUM_LONG = 21
VOLATILITY_WINDOW = 21

# ── Quality thresholds ─────────────────────────────────────────
MAX_MISSING_PCT = 5.0       # max % of missing values before warning
OUTLIER_STD_THRESHOLD = 5   # std deviations for outlier detection
MIN_ROWS_REQUIRED = 100     # minimum rows to proceed with modeling
