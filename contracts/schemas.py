"""
Typed contracts between agents.

Each contract is a Pydantic v2 model that defines the exact shape of data
flowing from one agent to the next.  This provides:
  - Runtime validation at every hand-off.
  - Serializable audit trail (JSON).
  - Self-documenting API between pipeline stages.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


def _run_id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Pipeline input ─────────────────────────────────────────────
class PipelineConfig(BaseModel):
    ticker: str
    start_date: str
    end_date: str | None = None
    interval: str = "1d"
    run_id: str = Field(default_factory=_run_id)
    use_claude: bool = True
    model: str = "claude-sonnet-4-6"


# ── Agent 1 → Agent 2 ─────────────────────────────────────────
class RawDataContract(BaseModel):
    run_id: str
    ticker: str
    raw_path: str
    n_rows: int
    date_range: dict[str, str]
    checksum: str
    timestamp: str = Field(default_factory=_now)


# ── Agent 2 → Agent 3 ─────────────────────────────────────────
class QualityReport(BaseModel):
    missing_values: dict[str, int] = Field(default_factory=dict)
    duplicates_removed: int = 0
    outliers_detected: dict[str, int] = Field(default_factory=dict)
    quality_score: float = 0.0
    notes: list[str] = Field(default_factory=list)


class CleanDataContract(BaseModel):
    run_id: str
    ticker: str
    clean_path: str
    n_rows: int
    n_cols: int
    quality_report: QualityReport
    schema_info: dict[str, str]
    timestamp: str = Field(default_factory=_now)


# ── Agent 3 → Output ──────────────────────────────────────────
class ModelMetrics(BaseModel):
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    total_return: float = 0.0
    buy_and_hold_return: float = 0.0
    alpha: float = 0.0


class ModelOutputContract(BaseModel):
    run_id: str
    ticker: str
    model_name: str
    features_used: list[str]
    metrics: ModelMetrics
    signals_path: str
    report_path: str
    tools_executed: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=_now)


# ── Final pipeline result ─────────────────────────────────────
class PipelineResult(BaseModel):
    run_id: str
    config: PipelineConfig
    raw_contract: RawDataContract | None = None
    clean_contract: CleanDataContract | None = None
    model_contract: ModelOutputContract | None = None
    status: str = "pending"
    duration_seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)
