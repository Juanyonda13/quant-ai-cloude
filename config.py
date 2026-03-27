"""
Centralized configuration for the Quant AI Multi-Agent Pipeline.
All magic numbers and tunable parameters live here.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # loads .env if present, silently skips if not

# ── Project paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "clean"
OUTPUT_PATH = PROJECT_ROOT / "data" / "outputs"
LOG_PATH = PROJECT_ROOT / "logs"

# ── Market data (overridable via .env) ─────────────────────────
TICKER = os.getenv("TICKER", "SPY")
START_DATE = os.getenv("START_DATE", "2022-01-01")
END_DATE = os.getenv("END_DATE") or None  # defaults to today
INTERVAL = "1d"

# ── Claude API ─────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
_env_model = os.getenv("ANTHROPIC_MODEL", "sonnet")
ANTHROPIC_MODEL = {
    "opus": "claude-opus-4-6",
    "sonnet": "claude-sonnet-4-6",
    "haiku": "claude-haiku-4-5-20251001",
}.get(_env_model, "claude-sonnet-4-6")
AVAILABLE_MODELS = {
    "opus": "claude-opus-4-6",
    "sonnet": "claude-sonnet-4-6",
    "haiku": "claude-haiku-4-5-20251001",
}

# ── Modeling ───────────────────────────────────────────────────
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
