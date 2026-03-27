"""
Agent 2 — Data Cleaning & Standardization.

Responsibilities:
  - Load raw data from Agent 1's output.
  - Detect and fix quality issues (nulls, duplicates, outliers).
  - Normalize schema (lowercase cols, proper dtypes, sorted index).
  - Produce a scored quality report.
  - Persist clean data layer.

Skills used: skills.cleaning_skills
"""
from __future__ import annotations

import pandas as pd

from agents.base_agent import BaseAgent
from contracts.schemas import CleanDataContract, QualityReport, RawDataContract
from skills import cleaning_skills


class DataCleaningAgent(BaseAgent):
    name = "data_cleaning"
    description = "Cleans, validates, and standardizes raw market data"

    def __init__(self, use_claude: bool = True):
        super().__init__(use_claude)
        self._df: pd.DataFrame | None = None
        self._issues: dict = {}

        self._tools_registry = {
            "load_raw_data": self._tool_load,
            "detect_quality_issues": self._tool_detect,
            "fix_missing_values": self._tool_fix_missing,
            "remove_duplicates": self._tool_remove_dups,
            "normalize_schema": self._tool_normalize,
            "compute_quality_score": self._tool_score,
            "save_clean_data": self._tool_save,
        }

    # ── Tool implementations ───────────────────────────────────

    def _tool_load(self, raw_path: str) -> dict:
        self._df = cleaning_skills.load_raw_data(raw_path)
        return {
            "status": "ok",
            "rows": len(self._df),
            "columns": list(self._df.columns),
            "dtypes": {c: str(d) for c, d in self._df.dtypes.items()},
        }

    def _tool_detect(self) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        self._issues = cleaning_skills.detect_quality_issues(self._df)
        return self._issues

    def _tool_fix_missing(self, strategy: str = "ffill") -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        self._df, n_fixed = cleaning_skills.fix_missing_values(self._df)
        return {"n_fixed": n_fixed, "strategy": strategy}

    def _tool_remove_dups(self) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        self._df, n_removed = cleaning_skills.remove_duplicates(self._df)
        return {"n_removed": n_removed}

    def _tool_normalize(self) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        self._df = cleaning_skills.normalize_schema(self._df)
        return {
            "columns": list(self._df.columns),
            "dtypes": {c: str(d) for c, d in self._df.dtypes.items()},
            "index_type": str(type(self._df.index).__name__),
        }

    def _tool_score(self) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        score = cleaning_skills.compute_quality_score(self._df, self._issues)
        return {"quality_score": score}

    def _tool_save(self, ticker: str, run_id: str) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        path, schema_info = cleaning_skills.save_clean_data(self._df, ticker, run_id)
        return {"path": path, "schema_info": schema_info}

    # ── Tool schemas ───────────────────────────────────────────

    @property
    def _tools_meta(self) -> dict:
        return {
            "load_raw_data": {
                "description": "Load a raw parquet file into memory for cleaning.",
                "input_schema": {
                    "type": "object",
                    "properties": {"raw_path": {"type": "string"}},
                    "required": ["raw_path"],
                },
            },
            "detect_quality_issues": {
                "description": "Scan data for missing values, duplicates, and outliers.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "fix_missing_values": {
                "description": "Impute missing values using forward-fill for prices and interpolation for volume.",
                "input_schema": {
                    "type": "object",
                    "properties": {"strategy": {"type": "string", "default": "ffill"}},
                },
            },
            "remove_duplicates": {
                "description": "Remove duplicate index entries.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "normalize_schema": {
                "description": "Standardize column names to lowercase, ensure proper dtypes and DatetimeIndex.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "compute_quality_score": {
                "description": "Compute a 0-100 quality score based on completeness, consistency, and accuracy.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "save_clean_data": {
                "description": "Persist cleaned data as parquet with schema metadata.",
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

    def run(self, raw_contract: RawDataContract) -> CleanDataContract:
        self.log_event("start", {"raw_path": raw_contract.raw_path, "run_id": raw_contract.run_id})

        if self._use_claude:
            self.log_event("mode", {"mode": "claude-orchestrated"})
            self.call_claude_with_tools(
                system_prompt=(
                    "You are a data quality specialist for financial markets. "
                    "Your job is to clean and standardize raw OHLCV data. "
                    "Follow this order: 1) load_raw_data, 2) detect_quality_issues, "
                    "3) fix_missing_values, 4) remove_duplicates, 5) normalize_schema, "
                    "6) compute_quality_score, 7) save_clean_data. "
                    "Report all quality issues you find."
                ),
                user_message=(
                    f"Clean the raw data at {raw_contract.raw_path}. "
                    f"Ticker: {raw_contract.ticker}, run_id: {raw_contract.run_id}."
                ),
            )
        else:
            self.log_event("mode", {"mode": "offline"})
            self._tool_load(raw_contract.raw_path)
            self._tool_detect()
            self._tool_fix_missing()
            self._tool_remove_dups()
            self._tool_normalize()
            self._tool_score()
            self._tool_save(raw_contract.ticker, raw_contract.run_id)

        # Build output contract
        df = self._df
        quality_score = cleaning_skills.compute_quality_score(df, self._issues) if df is not None else 0.0
        path, schema_info = cleaning_skills.save_clean_data(
            df, raw_contract.ticker, raw_contract.run_id
        ) if df is not None else ("", {})

        quality_report = QualityReport(
            missing_values=self._issues.get("missing_values", {}),
            duplicates_removed=self._issues.get("duplicates", 0),
            outliers_detected=self._issues.get("outliers", {}),
            quality_score=quality_score,
            notes=self._issues.get("warnings", []),
        )

        contract = CleanDataContract(
            run_id=raw_contract.run_id,
            ticker=raw_contract.ticker,
            clean_path=path,
            n_rows=len(df) if df is not None else 0,
            n_cols=len(df.columns) if df is not None else 0,
            quality_report=quality_report,
            schema_info=schema_info,
        )
        self.log_event("complete", contract.model_dump())
        return contract
