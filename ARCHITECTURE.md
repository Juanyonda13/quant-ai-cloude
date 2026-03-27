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

## Walk-forward backtesting

We use `TimeSeriesSplit` instead of random train/test split because:

- Financial data is autocorrelated — random splits leak future information.
- Walk-forward mimics how a model would actually be deployed: trained on past data, tested on unseen future data.
- Each fold adds more training data, testing if the model improves with more history.

## Trade-offs acknowledged

| Trade-off | Decision | Alternative considered |
|---|---|---|
| Single model vs ensemble | Single LogisticRegression | XGBoost ensemble — rejected for explainability and overfitting risk |
| Daily vs intraday | Daily bars | Intraday would need different data source and infrastructure |
| Long/flat vs long/short | Long when signal=1, flat when signal=0 | Long/short adds complexity and requires margin modeling |
| Forward fill vs drop | Forward fill for prices | Dropping missing rows loses too much data for small datasets |
| Claude per-agent vs one Claude call | Separate Claude call per agent | One large prompt loses agent separation and traceability |

## Claude Code usage

This entire project was built using Claude Code as a development tool:

- **Architecture design**: Claude Code helped evaluate trade-offs between frameworks (LangChain, CrewAI, custom) and recommended custom implementation for cleaner separation and lower dependency surface.
- **Code generation**: All agents, skills, contracts, and tests were generated through Claude Code with iterative refinement.
- **Integration**: Claude API is embedded in the agents themselves — each agent uses `tool_use` to let Claude orchestrate its skills.
- **Documentation**: This architecture note and README were generated with Claude Code.
