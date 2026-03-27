#!/usr/bin/env python3
"""
IAC MoneyLab — Quant AI Multi-Agent Pipeline

Entry point for the end-to-end quantitative research pipeline.

Usage:
    python main.py                          # default: SPY, Claude ON
    python main.py --ticker QQQ             # different ticker
    python main.py --no-claude              # skills-only mode (no API key needed)
    python main.py --ticker GLD --start 2023-01-01
"""
import argparse
import json
import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import AVAILABLE_MODELS, END_DATE, INTERVAL, OUTPUT_PATH, START_DATE, TICKER
from contracts.schemas import PipelineConfig
from orchestrator.pipeline import QuantPipeline


def main() -> None:
    model_choices = list(AVAILABLE_MODELS.keys())

    parser = argparse.ArgumentParser(
        description="Quant AI Multi-Agent Pipeline — IAC MoneyLab",
    )
    parser.add_argument("--ticker", default=TICKER, help=f"Ticker symbol (default: {TICKER})")
    parser.add_argument("--start", default=START_DATE, help=f"Start date YYYY-MM-DD (default: {START_DATE})")
    parser.add_argument("--end", default=END_DATE, help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--interval", default=INTERVAL, help=f"Data interval (default: {INTERVAL})")
    parser.add_argument("--model", choices=model_choices, default="sonnet",
                        help=f"Claude model to use: {', '.join(model_choices)} (default: sonnet)")
    parser.add_argument("--no-claude", action="store_true", help="Run without Claude API (skills-only mode)")
    args = parser.parse_args()

    model_id = AVAILABLE_MODELS[args.model]

    config = PipelineConfig(
        ticker=args.ticker.upper(),
        start_date=args.start,
        end_date=args.end,
        interval=args.interval,
        use_claude=not args.no_claude,
        model=model_id,
    )

    pipeline = QuantPipeline(config)
    result = pipeline.run()

    # Save pipeline result
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_PATH / f"pipeline_result_{result.run_id}.json"
    result_path.write_text(result.model_dump_json(indent=2))
    print(f"Full result saved to: {result_path}")


if __name__ == "__main__":
    main()
