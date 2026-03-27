# Technical Architecture Note

## Why this architecture

The core insight is that **agents are not scripts**. A script runs steps in order. An agent reasons about which step to take next. This distinction matters because:

1. **Claude decides tool order** — If data validation finds issues, Claude can adapt its cleaning strategy. A script just runs step 3 regardless of step 2's output.
2. **Contracts enforce boundaries** — Each agent only sees its input contract and produces its output contract. No shared mutable state. This makes agents independently testable and replaceable.
3. **Skills are reusable** — The Python functions in `skills/` are pure functions with no Claude dependency. They can be called from agents, tests, notebooks, or a future REST API.

## Layer separation

```
Claude API (reasoning)  →  Agents (orchestration)  →  Skills (computation)  →  Data (persistence)
```

- **Claude API**: Decides which tool to call, interprets results, generates narrative.
- **Agents**: Wrap skills as tools, manage state, enforce contracts.
- **Skills**: Pure Python functions. No side effects except file I/O. No AI dependency.
- **Data**: Parquet files with JSON metadata sidecars for full traceability.

## Why LogisticRegression over complex models

Financial data is noisy with low signal-to-noise ratio. Complex models (LSTM, XGBoost) tend to overfit on daily returns with ~500 data points. LogisticRegression:

- Is convex → guaranteed global optimum.
- Coefficients are directly interpretable as feature importance.
- Regularization (L2 by default) controls overfitting.
- Fast to train → enables proper walk-forward cross-validation.

The model's job is not to maximize accuracy — it's to provide a **systematic, reproducible signal** that can be evaluated with proper risk metrics.

## Walk-forward backtesting and temporal alignment

We use `TimeSeriesSplit` for both cross-validation **and** backtest signal generation.

### Signal generation (out-of-sample only)

The backtest equity curve is built **exclusively from out-of-sample predictions**:
- For each fold, the model is retrained on past data and predicts only on the unseen test portion.
- This avoids lookahead bias entirely — no training data is ever used to generate signals.
- Financial data is autocorrelated — random splits would leak future information.
- Each fold adds more training data, testing if the model improves with more history.
- A separate final model is trained on all data **only** for feature importance inspection, never for signal generation.

### Temporal alignment (critical correctness detail)

The backtest output uses the following convention:

```
At close of day t:
  1. Observe features[t] (all computed from data up to and including t)
  2. Model generates signal[t] (0 = flat, 1 = long)
  3. If signal[t] = 1, enter long position at close[t]
  4. Exit at close[t+1]
  5. Realized return = fwd_return[t] = close[t+1] / close[t] - 1
```

The output CSV contains explicit columns for auditability:

| Column | Definition | Temporal meaning |
|--------|-----------|-----------------|
| `signal[t]` | Model prediction at close of day t | Decision point |
| `fwd_return[t]` | `close[t+1]/close[t] - 1` | Return earned IF going long |
| `strategy_return[t]` | `signal[t] * fwd_return[t]` | Actual strategy P&L |
| `bh_return[t]` | `fwd_return[t]` | Buy-and-hold P&L |

**Why this matters**: A common backtest error is multiplying `signal[t]` by `daily_return[t]` (the return from t-1 to t), which applies the signal to a return that already occurred before the decision was made. Our implementation explicitly uses `fwd_return[t]` to ensure the signal is only applied to future returns.

## Contract validation and integrity

Each pipeline stage validates its output contract before passing it forward:

- **RawDataContract**: Parquet file exists, n_rows > 0.
- **CleanDataContract**: Parquet file exists, n_rows > 0.
- **ModelOutputContract**: Signals file exists, report file exists, features_used is non-empty, metrics are not all-zero.

In Claude mode, the modeling agent validates that critical tools (`train_model`, `run_backtest`, `compute_metrics`) were executed before building the contract. If Claude skipped any critical tool, the agent raises an error rather than producing an incomplete contract. The `tools_executed` field in the contract records exactly which tools were called and in what order for full auditability.

## Agentic behavior — honest assessment

In Claude mode, each agent genuinely delegates tool orchestration to Claude via `tool_use`. Claude receives tool descriptions and decides the order of execution. Observed behavior:

- **Agent 2 (Cleaning)**: When data has no missing values or duplicates, Claude skips `fix_missing_values` and `remove_duplicates` entirely. This is genuine adaptive behavior — the agent responds to intermediate results rather than following a script.
- **Agent 3 (Modeling)**: Claude calls all 8 tools in a logical sequence and generates a multi-paragraph narrative analysis tailored to the specific results.

However, the **overall pipeline** is sequential: Agent 1 → Agent 2 → Agent 3. Inter-agent orchestration is not agentic (no replanning between agents). This is a deliberate design choice — contracts enforce strict boundaries, and the pipeline fails fast on any stage error.

## Trade-offs acknowledged

| Trade-off | Decision | Alternative considered |
|---|---|---|
| Single model vs ensemble | Single LogisticRegression | XGBoost ensemble — rejected for explainability and overfitting risk |
| Daily vs intraday | Daily bars | Intraday would need different data source and infrastructure |
| Long/flat vs long/short | Long when signal=1, flat when signal=0 | Long/short adds complexity and requires margin modeling |
| Forward fill vs drop | Forward fill for prices | Dropping missing rows loses too much data for small datasets |
| Claude per-agent vs one Claude call | Separate Claude call per agent | One large prompt loses agent separation and traceability |
| Honest alpha vs flattering results | Report true OOS alpha (often negative) | Temporal misalignment would inflate alpha but be indefensible |
| Transaction costs | Not modeled (pre-cost returns) | Including costs requires broker-specific commission models |

## Claude Code usage

This entire project was built using Claude Code as a development tool:

- **Architecture design**: Claude Code helped evaluate trade-offs between frameworks (LangChain, CrewAI, custom) and recommended custom implementation for cleaner separation and lower dependency surface.
- **Code generation**: All agents, skills, contracts, and tests were generated through Claude Code with iterative refinement.
- **Integration**: Claude API is embedded in the agents themselves — each agent uses `tool_use` to let Claude orchestrate its skills.
- **Documentation**: This architecture note and README were generated with Claude Code.
