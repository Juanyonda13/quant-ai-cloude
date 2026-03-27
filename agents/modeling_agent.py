"""
Agent 3 — Quantitative Modeling.

Responsibilities:
  - Load clean data from Agent 2's output.
  - Engineer technical features (RSI, MACD, Bollinger, momentum, etc.).
  - Train a walk-forward LogisticRegression model.
  - Run backtest and compute risk-adjusted metrics.
  - Generate an AI-powered narrative analysis (via Claude).
  - Persist all outputs.

Skills used: skills.modeling_skills
"""
from __future__ import annotations

import json

import pandas as pd

from agents.base_agent import BaseAgent
from contracts.schemas import CleanDataContract, ModelMetrics, ModelOutputContract
from skills import modeling_skills


class QuantModelingAgent(BaseAgent):
    name = "quant_modeling"
    description = "Trains quantitative models, backtests, and generates analysis"

    def __init__(self, use_claude: bool = True, model: str = "claude-sonnet-4-6"):
        super().__init__(use_claude, model)
        self._df: pd.DataFrame | None = None
        self._features: pd.DataFrame | None = None
        self._target: pd.Series | None = None
        self._sklearn_model = None
        self._cv_results: dict = {}
        self._feature_names: list[str] = []
        self._backtest: pd.DataFrame | None = None
        self._metrics: dict = {}
        self._importance: dict = {}

        self._tools_registry = {
            "load_clean_data": self._tool_load,
            "engineer_features": self._tool_features,
            "prepare_target": self._tool_target,
            "train_model": self._tool_train,
            "run_backtest": self._tool_backtest,
            "compute_metrics": self._tool_metrics,
            "get_feature_importance": self._tool_importance,
            "save_outputs": self._tool_save,
        }

    # ── Tool implementations ───────────────────────────────────

    def _tool_load(self, clean_path: str) -> dict:
        self._df = pd.read_parquet(clean_path, engine="pyarrow")
        return {
            "status": "ok",
            "rows": len(self._df),
            "columns": list(self._df.columns),
        }

    def _tool_features(self) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        self._features = modeling_skills.engineer_features(self._df)
        return {
            "features": list(self._features.columns),
            "n_features": len(self._features.columns),
            "n_rows": len(self._features),
            "non_null_rows": int(self._features.dropna().shape[0]),
        }

    def _tool_target(self, horizon: int = 1) -> dict:
        if self._df is None:
            return {"error": "No data loaded."}
        self._target = modeling_skills.prepare_target(self._df, horizon)
        valid = self._target.dropna()
        return {
            "total": len(self._target),
            "valid": len(valid),
            "class_1_pct": round(float(valid.mean()) * 100, 2),
            "class_0_pct": round(float((1 - valid).mean()) * 100, 2),
        }

    def _tool_train(self) -> dict:
        if self._features is None or self._target is None:
            return {"error": "Features or target not ready."}
        self._sklearn_model, self._cv_results, self._feature_names = modeling_skills.train_model(
            self._features, self._target
        )
        return self._cv_results

    def _tool_backtest(self) -> dict:
        if self._sklearn_model is None or self._df is None or self._features is None:
            return {"error": "Model not trained."}
        self._backtest = modeling_skills.run_backtest(self._df, self._features, self._sklearn_model)
        return {
            "n_signals": len(self._backtest),
            "long_days": int((self._backtest["signal"] == 1).sum()),
            "flat_days": int((self._backtest["signal"] == 0).sum()),
            "final_equity": round(float(self._backtest["strategy_equity"].iloc[-1]), 4),
        }

    def _tool_metrics(self) -> dict:
        if self._backtest is None:
            return {"error": "Backtest not run."}
        self._metrics = modeling_skills.compute_metrics(self._backtest)
        return self._metrics

    def _tool_importance(self) -> dict:
        if self._sklearn_model is None:
            return {"error": "Model not trained."}
        self._importance = modeling_skills.get_feature_importance(self._sklearn_model, self._feature_names)
        return self._importance

    def _tool_save(self, ticker: str, run_id: str, narrative: str = "") -> dict:
        if self._backtest is None:
            return {"error": "No backtest data."}
        signals_path, report_path = modeling_skills.save_outputs(
            self._backtest, self._metrics, self._importance,
            self._cv_results, ticker, run_id, narrative,
        )
        return {"signals_path": signals_path, "report_path": report_path}

    # ── Tool schemas ───────────────────────────────────────────

    @property
    def _tools_meta(self) -> dict:
        return {
            "load_clean_data": {
                "description": "Load clean parquet data for modeling.",
                "input_schema": {
                    "type": "object",
                    "properties": {"clean_path": {"type": "string"}},
                    "required": ["clean_path"],
                },
            },
            "engineer_features": {
                "description": "Compute technical features: returns, RSI, MACD, Bollinger, momentum, volatility, volume ratio, ATR.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "prepare_target": {
                "description": "Create binary target variable: 1 if forward return > 0.",
                "input_schema": {
                    "type": "object",
                    "properties": {"horizon": {"type": "integer", "default": 1}},
                },
            },
            "train_model": {
                "description": "Train LogisticRegression with TimeSeriesSplit cross-validation.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "run_backtest": {
                "description": "Generate signals and compute strategy equity curve vs buy-and-hold.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "compute_metrics": {
                "description": "Compute Sharpe, Sortino, Max Drawdown, Calmar, Win Rate, Alpha.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "get_feature_importance": {
                "description": "Extract feature importances from model coefficients.",
                "input_schema": {"type": "object", "properties": {}},
            },
            "save_outputs": {
                "description": "Save signals CSV, metrics JSON, and narrative report.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string"},
                        "run_id": {"type": "string"},
                        "narrative": {"type": "string", "default": ""},
                    },
                    "required": ["ticker", "run_id"],
                },
            },
        }

    # ── AI narrative ───────────────────────────────────────────

    def _generate_narrative(self, ticker: str) -> str:
        """Use Claude to write a quant analysis of the backtest results."""
        if not self._client:
            return self._generate_offline_narrative(ticker)

        prompt = (
            f"You are a quantitative analyst. Write a concise 3-paragraph analysis for ticker {ticker}.\n\n"
            f"Model: LogisticRegression with walk-forward cross-validation.\n"
            f"CV Results: {json.dumps(self._cv_results)}\n"
            f"Backtest Metrics: {json.dumps(self._metrics)}\n"
            f"Top Features: {json.dumps(dict(list(self._importance.items())[:5]))}\n\n"
            "Paragraph 1: What the model found (key signals, predictive features).\n"
            "Paragraph 2: Risk assessment (drawdown, volatility, Sharpe interpretation).\n"
            "Paragraph 3: Practical recommendations and limitations.\n"
            "Be specific with numbers. Write for an institutional audience."
        )
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            self.logger.warning(f"Narrative generation failed: {e}")
            return self._generate_offline_narrative(ticker)

    def _generate_offline_narrative(self, ticker: str) -> str:
        """Fallback narrative without Claude API."""
        m = self._metrics
        top_feat = list(self._importance.keys())[:3]
        return (
            f"Quantitative Analysis for {ticker}\n\n"
            f"The LogisticRegression model identified {', '.join(top_feat)} as the most predictive features "
            f"with a cross-validation accuracy of {self._cv_results.get('mean_accuracy', 'N/A')}. "
            f"The strategy achieved a total return of {m.get('total_return', 0):.2%} "
            f"vs buy-and-hold return of {m.get('buy_and_hold_return', 0):.2%}.\n\n"
            f"Risk metrics show a Sharpe ratio of {m.get('sharpe_ratio', 0):.2f}, "
            f"Sortino ratio of {m.get('sortino_ratio', 0):.2f}, "
            f"and maximum drawdown of {m.get('max_drawdown', 0):.2%}. "
            f"Win rate stands at {m.get('win_rate', 0):.1%}.\n\n"
            f"The model provides a systematic framework for signal generation but should be "
            f"validated with out-of-sample data and transaction cost analysis before deployment."
        )

    # ── Main execution ─────────────────────────────────────────

    def run(self, clean_contract: CleanDataContract) -> ModelOutputContract:
        self._add_run_log_handler(clean_contract.run_id)
        self.log_event("start", {"clean_path": clean_contract.clean_path, "run_id": clean_contract.run_id})

        if self._use_claude:
            self.log_event("mode", {"mode": "claude-orchestrated"})
            self.call_claude_with_tools(
                system_prompt=(
                    "You are a quantitative researcher. Your job is to build, backtest, "
                    "and evaluate a trading model. You have tools to load data, engineer "
                    "features, prepare targets, train models, run backtests, compute metrics, "
                    "extract feature importance, and save outputs. "
                    "Analyze the results of each step and use your judgment to decide "
                    "what to do next. If CV accuracy is poor, note it in your analysis. "
                    "Always compute metrics and feature importance before saving."
                ),
                user_message=(
                    f"Build a quantitative model for {clean_contract.ticker}. "
                    f"Clean data is at {clean_contract.clean_path}. "
                    f"Run_id: {clean_contract.run_id}."
                ),
            )
        else:
            self.log_event("mode", {"mode": "offline"})
            self._tool_load(clean_contract.clean_path)
            self._tool_features()
            self._tool_target()
            self._tool_train()
            self._tool_backtest()
            self._tool_metrics()
            self._tool_importance()

        # Validate critical state was populated (guards against Claude skipping tools)
        missing = []
        if self._sklearn_model is None:
            missing.append("train_model")
        if self._backtest is None:
            missing.append("run_backtest")
        if not self._metrics:
            missing.append("compute_metrics")
        if missing:
            self.log_event("incomplete_tools", {"missing": missing})
            raise RuntimeError(
                f"Modeling incomplete — critical tools not executed: {', '.join(missing)}. "
                "Cannot produce a valid ModelOutputContract."
            )

        # Generate AI narrative
        narrative = self._generate_narrative(clean_contract.ticker)
        self.log_event("narrative_generated", {"length": len(narrative)})

        # Save final outputs with narrative
        signals_path, report_path = modeling_skills.save_outputs(
            self._backtest, self._metrics, self._importance,
            self._cv_results, clean_contract.ticker, clean_contract.run_id, narrative,
        )

        contract = ModelOutputContract(
            run_id=clean_contract.run_id,
            ticker=clean_contract.ticker,
            model_name="LogisticRegression",
            features_used=self._feature_names,
            metrics=ModelMetrics(**self._metrics),
            signals_path=signals_path,
            report_path=report_path,
            tools_executed=list(self._tools_executed),
        )
        self.log_event("complete", contract.model_dump())
        return contract
