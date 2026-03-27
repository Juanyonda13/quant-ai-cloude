# Quant AI Multi-Agent Pipeline

> IAC MoneyLab — Technical Assessment: AI Agent & Quant Developer

Ecosistema multiagente para research cuantitativo, construido con Python, Claude API, y yfinance.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR (pipeline.py)                    │
│         Coordinates agents · Passes typed contracts             │
│         Error handling · Pipeline traceability                   │
├─────────────┬─────────────────────┬─────────────────────────────┤
│             │                     │                             │
│  ┌──────────▼──────────┐  ┌──────▼──────────────┐  ┌──────────▼──────────┐
│  │   AGENT 1           │  │   AGENT 2           │  │   AGENT 3           │
│  │   Data Extraction   │  │   Data Cleaning     │  │   Quant Modeling    │
│  │                     │  │                     │  │                     │
│  │ Skills:             │  │ Skills:             │  │ Skills:             │
│  │ • fetch_market_data │  │ • detect_quality    │  │ • engineer_features │
│  │ • validate_raw_data │  │ • fix_missing       │  │ • train_model       │
│  │ • save_raw_data     │  │ • remove_duplicates │  │ • run_backtest      │
│  │                     │  │ • normalize_schema  │  │ • compute_metrics   │
│  │ Output:             │  │ • quality_score     │  │ • AI narrative      │
│  │ RawDataContract     │  │                     │  │                     │
│  │ (parquet + meta)    │  │ Output:             │  │ Output:             │
│  └──────────┬──────────┘  │ CleanDataContract   │  │ ModelOutputContract │
│             │             │ (parquet + QC)      │  │ (signals + report)  │
│             └──────►──────┴──────────┬──────────┘  └──────────┬──────────┘
│                                      └──────────►─────────────┘
└─────────────────────────────────────────────────────────────────┘

Data flow:  PipelineConfig → RawDataContract → CleanDataContract → ModelOutputContract
Storage:    data/raw/        data/clean/        data/outputs/
```

## How agents use Claude

Each agent wraps the Anthropic Claude API with **tool_use**:

1. The agent sends a system prompt (role) + user message (task) to Claude.
2. Claude decides which tools to call and in what order.
3. The agent executes the tool (a Python skill function) and returns the result.
4. Claude reasons about the result and calls the next tool.
5. The loop continues until Claude returns a final text response.

This means Claude **orchestrates the skills intelligently** rather than following a hardcoded sequence.

## Setup

```bash
# 1. Clone and enter project
cd Quant-IA-Cloude

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Then edit .env with your values
```

### .env properties

| Variable | Required | Default | Description |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | Yes* | — | Your Anthropic API key from console.anthropic.com |
| `TICKER` | No | `SPY` | Default ticker symbol |
| `START_DATE` | No | `2022-01-01` | Default start date |
| `ANTHROPIC_MODEL` | No | `sonnet` | Default Claude model (`opus`, `sonnet`, `haiku`) |

> *Only required if using Claude mode. The pipeline runs fully without it via `--no-claude`.

## Usage

```bash
# Default: SPY with Claude Sonnet
python main.py

# Custom ticker and date range
python main.py --ticker QQQ --start 2023-01-01

# Choose Claude model
python main.py --model opus          # claude-opus-4-6   — most powerful
python main.py --model sonnet        # claude-sonnet-4-6 — default, balanced
python main.py --model haiku         # claude-haiku-4-5  — fastest, cheapest

# Combine model + ticker
python main.py --model opus --ticker QQQ --start 2023-01-01

# Offline mode (no API key needed)
python main.py --no-claude

# Different asset
python main.py --ticker GLD --start 2022-06-01
```

## Project Structure

```
├── agents/
│   ├── base_agent.py        # Abstract base: Claude client, tool_use loop, logging
│   ├── data_agent.py        # Agent 1: yfinance extraction + validation
│   ├── cleaning_agent.py    # Agent 2: QC, imputation, schema normalization
│   └── modeling_agent.py    # Agent 3: features, ML model, backtest, AI narrative
├── contracts/
│   └── schemas.py           # Pydantic v2 typed contracts between agents
├── skills/
│   ├── data_skills.py       # Pure functions: fetch, validate, save raw data
│   ├── cleaning_skills.py   # Pure functions: clean, normalize, score quality
│   └── modeling_skills.py   # Pure functions: features, train, backtest, metrics
├── orchestrator/
│   └── pipeline.py          # Coordinates agent sequence, error handling
├── data/
│   ├── raw/                 # Parquet + metadata from Agent 1
│   ├── clean/               # Parquet + metadata from Agent 2
│   └── outputs/             # Signals CSV, report JSON from Agent 3
├── logs/                    # Structured JSON pipeline logs
├── tests/                   # pytest: unit, integration, contract, integrity tests
├── examples/                # Sample pipeline output (versionado)
├── config.py                # All configuration — no magic numbers in code
├── main.py                  # CLI entry point
└── ARCHITECTURE.md          # Technical decisions and trade-offs
```

## Key Technical Decisions

| Decision | Why |
|---|---|
| **SPY as default asset** | Most liquid ETF, institutional-grade data, ~500 trading days in 2y — sufficient for ML without overfitting risk |
| **LogisticRegression** | Explainable (coefficients = feature importance), avoids overfitting on small financial datasets, L-BFGS solver for convex optimization |
| **Walk-forward CV** | TimeSeriesSplit prevents lookahead bias — each fold trains only on past data, signals applied to forward returns only (see ARCHITECTURE.md) |
| **Pydantic v2 contracts** | Type safety at every agent boundary, runtime validation, JSON-serializable for audit trail |
| **Parquet storage** | Columnar format, preserves dtypes, 5-10x smaller than CSV, production standard |
| **Claude tool_use** | Agents are genuinely agentic — Claude decides tool order based on intermediate results, not hardcoded |
| **Graceful degradation** | `--no-claude` flag runs all skills sequentially without API, ensuring reproducibility anywhere |
| **Structured JSON logging** | Per-run log files are JSON lines (one JSON object per event), enabling programmatic analysis and audit |
| **Env var overrides** | `.env` overrides defaults for `TICKER`, `START_DATE`, `ANTHROPIC_MODEL` — config reads from env first |

## Sample Output

The `examples/` directory contains a complete pipeline run output:
- `sample_pipeline_result.json` — full pipeline result with all contracts
- `sample_report.json` — model metrics, feature importance, and narrative
- `sample_pipeline.log` — per-run structured log

## Running Tests

```bash
# All offline tests (reproducible, no network needed)
pytest tests/ -v -m "not network"

# Include network-dependent tests (requires yfinance)
pytest tests/ -v

# 48 total: 10 unit + 8 offline integration + 4 network integration
#          + 10 contract validation + 14 modeling integrity + 2 case sensitivity
```

## Claude Code Evidence

This project was designed, implemented, and tested using **Claude Code** (Anthropic's CLI tool). The entire codebase — architecture, agents, skills, contracts, tests, and documentation — was generated through an interactive Claude Code session, demonstrating:

- Architectural planning with senior-level trade-off analysis
- Modular code generation with proper separation of concerns
- Integration of the Claude API for intelligent agent orchestration
- Iterative testing and validation
