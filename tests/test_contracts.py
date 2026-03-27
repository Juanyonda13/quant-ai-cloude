"""Tests for contract schemas — validates boundaries between agents."""
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.schemas import (
    PipelineConfig,
    RawDataContract,
    CleanDataContract,
    QualityReport,
    ModelMetrics,
    ModelOutputContract,
    PipelineResult,
)


class TestPipelineConfig:
    def test_defaults(self):
        config = PipelineConfig(ticker="SPY", start_date="2023-01-01")
        assert config.interval == "1d"
        assert config.use_claude is True
        assert len(config.run_id) == 12

    def test_run_id_is_unique(self):
        c1 = PipelineConfig(ticker="SPY", start_date="2023-01-01")
        c2 = PipelineConfig(ticker="SPY", start_date="2023-01-01")
        assert c1.run_id != c2.run_id

    def test_ticker_required(self):
        with pytest.raises(ValidationError):
            PipelineConfig(start_date="2023-01-01")

    def test_serialization_roundtrip(self):
        config = PipelineConfig(ticker="QQQ", start_date="2023-06-01", use_claude=False)
        json_str = config.model_dump_json()
        restored = PipelineConfig.model_validate_json(json_str)
        assert restored.ticker == "QQQ"
        assert restored.use_claude is False


class TestRawDataContract:
    def test_validates_required_fields(self):
        contract = RawDataContract(
            run_id="abc123",
            ticker="SPY",
            raw_path="/tmp/test.parquet",
            n_rows=100,
            date_range={"start": "2023-01-01", "end": "2023-12-31"},
            checksum="d41d8cd98f00b204e9800998ecf8427e",
        )
        assert contract.n_rows == 100
        assert len(contract.timestamp) > 0  # auto-generated

    def test_missing_run_id_fails(self):
        with pytest.raises(ValidationError):
            RawDataContract(
                ticker="SPY",
                raw_path="/tmp/test.parquet",
                n_rows=100,
                date_range={},
                checksum="abc",
            )


class TestCleanDataContract:
    def test_quality_report_embedded(self):
        qr = QualityReport(quality_score=95.0, duplicates_removed=2)
        contract = CleanDataContract(
            run_id="abc123",
            ticker="SPY",
            clean_path="/tmp/clean.parquet",
            n_rows=98,
            n_cols=5,
            quality_report=qr,
            schema_info={"close": "float64"},
        )
        assert contract.quality_report.quality_score == 95.0
        assert contract.quality_report.duplicates_removed == 2


class TestModelMetrics:
    def test_defaults_are_zero(self):
        m = ModelMetrics()
        assert m.sharpe_ratio == 0.0
        assert m.alpha == 0.0

    def test_accepts_values(self):
        m = ModelMetrics(sharpe_ratio=1.5, max_drawdown=-0.15, win_rate=0.55)
        assert m.sharpe_ratio == 1.5


class TestModelOutputContract:
    def test_full_contract(self):
        contract = ModelOutputContract(
            run_id="abc123",
            ticker="SPY",
            model_name="LogisticRegression",
            features_used=["rsi_14", "macd_signal"],
            metrics=ModelMetrics(sharpe_ratio=0.8),
            signals_path="/tmp/signals.csv",
            report_path="/tmp/report.json",
        )
        assert contract.model_name == "LogisticRegression"
        assert len(contract.features_used) == 2


class TestPipelineResult:
    def test_success_result(self):
        config = PipelineConfig(ticker="SPY", start_date="2023-01-01", use_claude=False)
        result = PipelineResult(
            run_id=config.run_id,
            config=config,
            status="success",
            duration_seconds=5.2,
        )
        assert result.status == "success"
        assert result.errors == []

    def test_failed_result_with_errors(self):
        config = PipelineConfig(ticker="INVALID", start_date="2023-01-01")
        result = PipelineResult(
            run_id=config.run_id,
            config=config,
            status="failed",
            errors=["DataExtractionAgent: No data returned"],
        )
        assert len(result.errors) == 1
        assert result.raw_contract is None
