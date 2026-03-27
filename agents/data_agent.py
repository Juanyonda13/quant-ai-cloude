"""
Agent 1 — Data Extraction.

Responsibilities:
  - Fetch OHLCV data from yfinance.
  - Validate raw data integrity.
  - Persist a traceable raw layer (parquet + metadata).

Skills used: skills.data_skills
"""
from __future__ import annotations

import pandas as pd

from agents.base_agent import BaseAgent
from contracts.schemas import PipelineConfig, RawDataContract
from skills import data_skills


class DataExtractionAgent(BaseAgent):
    name = "data_extraction"
    description = "Fetches and validates raw market data from yfinance"

    def __init__(self, use_claude: bool = True):
        super().__init__(use_claude)
        self._df: pd.DataFrame | None = None
        self._validation: dict | None = None

        # Register tools
        self._tools_registry = {
            "fetch_market_data": self._tool_fetch,
            "validate_raw_data": self._tool_validate,
            "save_raw_data": self._tool_save,
        }

    # ── Tool implementations (wrappers around skills) ──────────

    def _tool_fetch(self, ticker: str, start_date: str, end_date: str = "", interval: str = "1d") -> dict:
        end = end_date if end_date else None
        self._df = data_skills.fetch_market_data(ticker, start_date, end, interval)
        return {
            "status": "ok",
            "rows": len(self._df),
            "columns": list(self._df.columns),
            "date_start": str(self._df.index.min().date()),
            "date_end": str(self._df.index.max().date()),
        }

    def _tool_validate(self, ticker: str) -> dict:
        if self._df is None:
            return {"error": "No data loaded. Call fetch_market_data first."}
        self._validation = data_skills.validate_raw_data(self._df, ticker)
        return self._validation

    def _tool_save(self, ticker: str, run_id: str) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        path, checksum = data_skills.save_raw_data(self._df, ticker, run_id)
        return {"path": path, "checksum": checksum}

    # ── Tool schemas for Claude ────────────────────────────────

    @property
    def _tools_meta(self) -> dict:
        return {
            "fetch_market_data": {
                "description": "Download OHLCV data from Yahoo Finance for a given ticker and date range.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string", "description": "Stock/ETF ticker symbol"},
                        "start_date": {"type": "string", "description": "Start date YYYY-MM-DD"},
                        "end_date": {"type": "string", "description": "End date YYYY-MM-DD (empty for today)"},
                        "interval": {"type": "string", "description": "Data interval: 1d, 1wk, 1mo"},
                    },
                    "required": ["ticker", "start_date"],
                },
            },
            "validate_raw_data": {
                "description": "Validate the fetched data for missing columns, nulls, duplicates, and negative prices.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string"},
                    },
                    "required": ["ticker"],
                },
            },
            "save_raw_data": {
                "description": "Save validated raw data as parquet with metadata sidecar for traceability.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string"},
                        "run_id": {"type": "string"},
                    },
                    "required": ["ticker", "run_id"],
                },
            },
        }

    # ── Main execution ─────────────────────────────────────────

    def run(self, config: PipelineConfig) -> RawDataContract:
        self.log_event("start", {"ticker": config.ticker, "run_id": config.run_id})

        if self._use_claude:
            self.log_event("mode", {"mode": "claude-orchestrated"})
            end_str = config.end_date or "today"
            self.call_claude_with_tools(
                system_prompt=(
                    "You are a financial data extraction specialist. "
                    "Your job is to fetch, validate, and store raw market data with full traceability. "
                    "Use the tools provided in this exact order: "
                    "1) fetch_market_data, 2) validate_raw_data, 3) save_raw_data. "
                    "Report any issues found during validation."
                ),
                user_message=(
                    f"Fetch {config.ticker} data from {config.start_date} to {end_str} "
                    f"with interval {config.interval}. "
                    f"Validate the data, then save it with run_id={config.run_id}."
                ),
            )
        else:
            self.log_event("mode", {"mode": "offline"})
            self._tool_fetch(config.ticker, config.start_date, config.end_date or "", config.interval)
            self._tool_validate(config.ticker)
            self._tool_save(config.ticker, config.run_id)

        # Build output contract
        df = self._df
        path, checksum = data_skills.save_raw_data(df, config.ticker, config.run_id) if df is not None else ("", "")

        contract = RawDataContract(
            run_id=config.run_id,
            ticker=config.ticker,
            raw_path=path,
            n_rows=len(df) if df is not None else 0,
            date_range={
                "start": str(df.index.min().date()) if df is not None else "",
                "end": str(df.index.max().date()) if df is not None else "",
            },
            checksum=checksum,
        )
        self.log_event("complete", contract.model_dump())
        return contract
