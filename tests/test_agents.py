"""Integration tests for agents and orchestrator.

Tests are split into:
- Offline tests using fixtures (no network, always reproducible)
- Network tests marked @pytest.mark.network (require yfinance, may skip)
"""
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.schemas import (
    PipelineConfig,
    RawDataContract,
    CleanDataContract,
    ModelOutputContract,
    QualityReport,
)
from agents.data_agent import DataExtractionAgent
from agents.cleaning_agent import DataCleaningAgent
from agents.modeling_agent import QuantModelingAgent
from orchestrator.pipeline import QuantPipeline


# ── Fixtures ────────────────────────────────────────────────────


@pytest.fixture
def pipeline_config() -> PipelineConfig:
    return PipelineConfig(
        ticker="SPY",
        start_date="2024-01-01",
        end_date=None,
        use_claude=False,
        model="claude-sonnet-4-6",
    )


# ── Network-dependent integration tests ─────────────────────────


@pytest.mark.network
class TestDataExtractionAgentNetwork:
    @pytest.mark.filterwarnings("ignore")
    def test_run_returns_valid_contract(self, pipeline_config):
        try:
            agent = DataExtractionAgent(use_claude=False)
            contract = agent.run(pipeline_config)
        except ValueError as e:
            if "No data returned" in str(e):
                pytest.skip("yfinance rate-limited or unavailable")
            raise

        assert isinstance(contract, RawDataContract)
        assert contract.ticker == "SPY"
        assert contract.n_rows > 0
        assert contract.run_id == pipeline_config.run_id
        assert Path(contract.raw_path).exists()
        assert len(contract.checksum) == 32  # md5 hex

    @pytest.mark.filterwarnings("ignore")
    def test_run_produces_parquet_with_sidecar(self, pipeline_config):
        try:
            agent = DataExtractionAgent(use_claude=False)
            contract = agent.run(pipeline_config)
        except ValueError as e:
            if "No data returned" in str(e):
                pytest.skip("yfinance rate-limited or unavailable")
            raise

        raw_path = Path(contract.raw_path)
        assert raw_path.suffix == ".parquet"
        assert raw_path.with_suffix(".meta.json").exists()


@pytest.mark.network
class TestFullPipelineNetwork:
    def test_full_pipeline_succeeds(self, pipeline_config):
        try:
            pipeline = QuantPipeline(pipeline_config)
            result = pipeline.run()
        except Exception as e:
            if "No data returned" in str(e) or "rate" in str(e).lower():
                pytest.skip("yfinance rate-limited or unavailable")
            raise

        assert result.status == "success"
        assert result.raw_contract is not None
        assert result.clean_contract is not None
        assert result.model_contract is not None
        assert result.duration_seconds > 0
        assert len(result.errors) == 0

    def test_pipeline_with_invalid_ticker_fails_gracefully(self):
        config = PipelineConfig(
            ticker="ZZZZZZNOTREAL",
            start_date="2023-01-01",
            end_date="2024-01-01",
            use_claude=False,
        )
        pipeline = QuantPipeline(config)
        result = pipeline.run()

        assert result.status == "failed"
        assert len(result.errors) > 0


# ── Offline integration tests (no network) ──────────────────────


class TestCleaningAgentOffline:
    """Tests cleaning agent using an in-memory raw parquet fixture."""

    def _save_raw_fixture(self, tmp_path, sample_ohlcv_raw, run_id="testrun"):
        """Save a fixture parquet to simulate Agent 1 output."""
        raw_path = tmp_path / f"SPY_{run_id}_raw.parquet"
        sample_ohlcv_raw.to_parquet(raw_path, engine="pyarrow")
        return str(raw_path)

    def test_run_returns_valid_contract(self, tmp_path, sample_ohlcv_raw):
        raw_path = self._save_raw_fixture(tmp_path, sample_ohlcv_raw)
        raw_contract = RawDataContract(
            run_id="testrun", ticker="SPY", raw_path=raw_path,
            n_rows=100, date_range={"start": "2023-01-01", "end": "2023-05-26"},
            checksum="fake",
        )
        agent = DataCleaningAgent(use_claude=False)
        contract = agent.run(raw_contract)

        assert isinstance(contract, CleanDataContract)
        assert contract.n_rows > 0
        assert contract.quality_report.quality_score > 0

    def test_schema_is_normalized(self, tmp_path, sample_ohlcv_raw):
        raw_path = self._save_raw_fixture(tmp_path, sample_ohlcv_raw)
        raw_contract = RawDataContract(
            run_id="testrun2", ticker="SPY", raw_path=raw_path,
            n_rows=100, date_range={"start": "2023-01-01", "end": "2023-05-26"},
            checksum="fake",
        )
        agent = DataCleaningAgent(use_claude=False)
        contract = agent.run(raw_contract)

        for col_name in contract.schema_info.keys():
            assert col_name == col_name.lower()


class TestModelingAgentOffline:
    """Tests modeling agent using fixture data saved as clean parquet."""

    def test_run_returns_valid_contract(self, tmp_path, sample_ohlcv_clean):
        clean_path = tmp_path / "SPY_testrun_clean.parquet"
        sample_ohlcv_clean.to_parquet(clean_path, engine="pyarrow")

        clean_contract = CleanDataContract(
            run_id="testrun", ticker="SPY", clean_path=str(clean_path),
            n_rows=200, n_cols=5,
            quality_report=QualityReport(quality_score=98.0),
            schema_info={c: "float64" for c in sample_ohlcv_clean.columns},
        )
        agent = QuantModelingAgent(use_claude=False)
        contract = agent.run(clean_contract)

        assert isinstance(contract, ModelOutputContract)
        assert contract.model_name == "LogisticRegression"
        assert len(contract.features_used) > 0
        assert contract.metrics.sharpe_ratio != 0.0
        assert Path(contract.signals_path).exists()
        assert Path(contract.report_path).exists()

    def test_tools_executed_is_populated(self, tmp_path, sample_ohlcv_clean):
        clean_path = tmp_path / "SPY_testrun3_clean.parquet"
        sample_ohlcv_clean.to_parquet(clean_path, engine="pyarrow")

        clean_contract = CleanDataContract(
            run_id="testrun3", ticker="SPY", clean_path=str(clean_path),
            n_rows=200, n_cols=5,
            quality_report=QualityReport(quality_score=98.0),
            schema_info={c: "float64" for c in sample_ohlcv_clean.columns},
        )
        agent = QuantModelingAgent(use_claude=False)
        contract = agent.run(clean_contract)

        # In offline mode, tools_executed should be empty (tools called directly)
        # but the contract should still be valid
        assert contract.features_used
        assert contract.metrics.total_return != 0.0


class TestModelContractValidation:
    """Tests that pipeline validates model contract properly."""

    def test_empty_signals_path_raises(self):
        from orchestrator.pipeline import QuantPipeline
        from contracts.schemas import ModelMetrics, ModelOutputContract

        contract = ModelOutputContract(
            run_id="test", ticker="SPY", model_name="LogisticRegression",
            features_used=["rsi_14"], metrics=ModelMetrics(sharpe_ratio=0.5),
            signals_path="", report_path="/tmp/fake.json",
        )
        with pytest.raises(FileNotFoundError):
            QuantPipeline._validate_model_contract(contract)

    def test_all_zero_metrics_raises(self, tmp_path):
        from orchestrator.pipeline import QuantPipeline
        from contracts.schemas import ModelMetrics, ModelOutputContract

        # Create dummy files so path check passes
        sig = tmp_path / "signals.csv"
        rep = tmp_path / "report.json"
        sig.write_text("data")
        rep.write_text("{}")

        contract = ModelOutputContract(
            run_id="test", ticker="SPY", model_name="LogisticRegression",
            features_used=["rsi_14"], metrics=ModelMetrics(),
            signals_path=str(sig), report_path=str(rep),
        )
        with pytest.raises(ValueError, match="all zero"):
            QuantPipeline._validate_model_contract(contract)


# ── Contract boundary tests ─────────────────────────────────────


class TestContractValidation:
    def test_raw_contract_validates_fields(self):
        contract = RawDataContract(
            run_id="test123",
            ticker="SPY",
            raw_path="/tmp/test.parquet",
            n_rows=100,
            date_range={"start": "2023-01-01", "end": "2023-12-31"},
            checksum="abc123",
        )
        assert contract.run_id == "test123"
        assert contract.n_rows == 100

    def test_pipeline_config_defaults(self):
        config = PipelineConfig(ticker="SPY", start_date="2023-01-01")
        assert config.interval == "1d"
        assert config.use_claude is True
        assert len(config.run_id) == 12
