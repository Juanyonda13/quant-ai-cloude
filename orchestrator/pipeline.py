"""
Orchestration layer — coordinates the three agents in sequence.

The pipeline is the single entry point for running the full flow.
It manages agent lifecycle, contract passing, error handling,
and produces a final PipelineResult with full traceability.
"""
from __future__ import annotations

import time
from pathlib import Path

from agents.data_agent import DataExtractionAgent
from agents.cleaning_agent import DataCleaningAgent
from agents.modeling_agent import QuantModelingAgent
from contracts.schemas import (
    PipelineConfig, PipelineResult, RawDataContract, CleanDataContract, ModelOutputContract,
)


class QuantPipeline:
    """End-to-end orchestrator for the multi-agent quant research pipeline."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.data_agent = DataExtractionAgent(use_claude=config.use_claude, model=config.model)
        self.cleaning_agent = DataCleaningAgent(use_claude=config.use_claude, model=config.model)
        self.modeling_agent = QuantModelingAgent(use_claude=config.use_claude, model=config.model)

    def run(self) -> PipelineResult:
        start = time.time()
        errors: list[str] = []
        raw_contract = None
        clean_contract = None
        model_contract = None

        print(f"\n{'='*60}")
        print(f"  Quant AI Pipeline — run_id: {self.config.run_id}")
        print(f"  Ticker: {self.config.ticker} | {self.config.start_date} → {self.config.end_date or 'today'}")
        mode = f"ON ({self.config.model})" if self.config.use_claude else "OFF (skills-only)"
        print(f"  Claude mode: {mode}")
        print(f"{'='*60}\n")

        # ── Stage 1: Data Extraction ───────────────────────────
        try:
            print("[1/3] Data Extraction Agent...")
            raw_contract = self.data_agent.run(self.config)
            self._validate_raw_contract(raw_contract)
            print(f"      ✓ {raw_contract.n_rows} rows fetched → {raw_contract.raw_path}")
        except Exception as e:
            errors.append(f"DataExtractionAgent: {e}")
            print(f"      ✗ Failed: {e}")
            return self._build_result(start, errors, raw_contract, clean_contract, model_contract)

        # ── Stage 2: Cleaning & Standardization ────────────────
        try:
            print("[2/3] Data Cleaning Agent...")
            clean_contract = self.cleaning_agent.run(raw_contract)
            self._validate_clean_contract(clean_contract)
            qr = clean_contract.quality_report
            print(f"      ✓ {clean_contract.n_rows} rows cleaned | quality score: {qr.quality_score}/100")
        except Exception as e:
            errors.append(f"DataCleaningAgent: {e}")
            print(f"      ✗ Failed: {e}")
            return self._build_result(start, errors, raw_contract, clean_contract, model_contract)

        # ── Stage 3: Quantitative Modeling ─────────────────────
        try:
            print("[3/3] Quant Modeling Agent...")
            model_contract = self.modeling_agent.run(clean_contract)
            self._validate_model_contract(model_contract)
            m = model_contract.metrics
            print(f"      ✓ Model: {model_contract.model_name}")
            print(f"        Sharpe: {m.sharpe_ratio:.2f} | Sortino: {m.sortino_ratio:.2f}")
            print(f"        MaxDD: {m.max_drawdown:.2%} | Win Rate: {m.win_rate:.1%}")
            print(f"        Return: {m.total_return:.2%} vs B&H: {m.buy_and_hold_return:.2%}")
            print(f"        Alpha: {m.alpha:.2%}")
        except Exception as e:
            errors.append(f"QuantModelingAgent: {e}")
            print(f"      ✗ Failed: {e}")

        return self._build_result(start, errors, raw_contract, clean_contract, model_contract)

    def _build_result(
        self, start: float, errors: list[str],
        raw_contract, clean_contract, model_contract,
    ) -> PipelineResult:
        duration = round(time.time() - start, 2)
        status = "success" if not errors else "partial_failure" if model_contract else "failed"

        result = PipelineResult(
            run_id=self.config.run_id,
            config=self.config,
            raw_contract=raw_contract,
            clean_contract=clean_contract,
            model_contract=model_contract,
            status=status,
            duration_seconds=duration,
            errors=errors,
        )

        print(f"\n{'='*60}")
        print(f"  Pipeline {status.upper()} in {duration}s")
        if errors:
            for e in errors:
                print(f"  ERROR: {e}")
        print(f"{'='*60}\n")

        return result

    @staticmethod
    def _validate_raw_contract(contract: RawDataContract) -> None:
        if not contract.raw_path or not Path(contract.raw_path).exists():
            raise FileNotFoundError(f"Raw data file not found: {contract.raw_path}")
        if contract.n_rows == 0:
            raise ValueError("Raw contract has 0 rows — extraction failed silently")

    @staticmethod
    def _validate_clean_contract(contract: CleanDataContract) -> None:
        if not contract.clean_path or not Path(contract.clean_path).exists():
            raise FileNotFoundError(f"Clean data file not found: {contract.clean_path}")
        if contract.n_rows == 0:
            raise ValueError("Clean contract has 0 rows — cleaning failed silently")

    @staticmethod
    def _validate_model_contract(contract: ModelOutputContract) -> None:
        if not contract.signals_path or not Path(contract.signals_path).exists():
            raise FileNotFoundError(f"Signals file not found: {contract.signals_path}")
        if not contract.report_path or not Path(contract.report_path).exists():
            raise FileNotFoundError(f"Report file not found: {contract.report_path}")
        if not contract.features_used:
            raise ValueError("Model contract has no features — modeling failed silently")
        m = contract.metrics
        if m.sharpe_ratio == 0.0 and m.total_return == 0.0 and m.max_drawdown == 0.0:
            raise ValueError("Model metrics are all zero — modeling likely incomplete")
