"""
Abstract base class for all pipeline agents.

Provides:
  - Anthropic Claude client with tool_use loop.
  - Structured JSON logging.
  - Graceful fallback when ANTHROPIC_API_KEY is not set.
"""
from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config import ANTHROPIC_MODEL, LOG_PATH


class BaseAgent(ABC):
    """Every agent inherits from this class."""

    name: str = "base"
    description: str = ""

    def __init__(self, use_claude: bool = True, model: str = ANTHROPIC_MODEL):
        self._use_claude = use_claude
        self._model = model
        self._client = None
        self._run_id: str | None = None
        self.logger = self._setup_logger()
        self._tools_registry: dict[str, Callable] = {}
        self._tools_executed: list[str] = []

        if use_claude:
            try:
                import anthropic
                self._client = anthropic.Anthropic()
            except Exception:
                self.logger.warning("Anthropic client unavailable — running in offline mode")
                self._use_claude = False

    # ── Logging ────────────────────────────────────────────────

    def _setup_logger(self) -> logging.Logger:
        LOG_PATH.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(f"agent.{self.name}")
        logger.setLevel(logging.DEBUG)

        if not logger.handlers:
            # Shared pipeline log — structured JSON lines
            fh = logging.FileHandler(LOG_PATH / "pipeline.log")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(fh)

            # Console — human-readable
            ch = logging.StreamHandler()
            ch.setLevel(logging.INFO)
            ch.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s"))
            logger.addHandler(ch)

        return logger

    def _add_run_log_handler(self, run_id: str) -> None:
        """Add a per-run log file handler for traceability."""
        self._run_id = run_id
        LOG_PATH.mkdir(parents=True, exist_ok=True)
        run_log = LOG_PATH / f"pipeline_{run_id}.log"
        # Avoid duplicates
        for h in self.logger.handlers:
            if isinstance(h, logging.FileHandler) and run_log.name in str(h.baseFilename):
                return
        fh = logging.FileHandler(run_log)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(fh)

    def log_event(self, event_type: str, data: dict | None = None) -> None:
        """Write a structured JSON log entry."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": self.name,
            "event": event_type,
            "data": data or {},
        }
        self.logger.info(json.dumps(entry, default=str))

    # ── Claude tool_use loop ───────────────────────────────────

    def _build_tools_schema(self) -> list[dict]:
        """Build Anthropic tools schema from the registered tools."""
        schemas: list[dict] = []
        for tool_name, meta in self._tools_meta.items():
            schemas.append({
                "name": tool_name,
                "description": meta["description"],
                "input_schema": meta["input_schema"],
            })
        return schemas

    def _execute_tool(self, tool_name: str, tool_input: dict) -> Any:
        """Dispatch a tool call to the registered Python function."""
        func = self._tools_registry.get(tool_name)
        if func is None:
            return {"error": f"Unknown tool: {tool_name}"}
        try:
            result = func(**tool_input)
            return result
        except Exception as e:
            self.logger.error(f"Tool {tool_name} failed: {e}")
            return {"error": str(e)}

    def call_claude_with_tools(
        self,
        system_prompt: str,
        user_message: str,
    ) -> str:
        """Run the agentic tool_use loop until Claude finishes."""
        if not self._client:
            return ""

        tools = self._build_tools_schema()
        messages: list[dict] = [{"role": "user", "content": user_message}]

        max_iterations = 15
        for _ in range(max_iterations):
            response = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=system_prompt,
                tools=tools,
                messages=messages,
            )

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                # Extract final text
                text_parts = [
                    block.text for block in response.content if hasattr(block, "text")
                ]
                return "\n".join(text_parts)

            # Execute tool calls
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    self.log_event("tool_call", {"tool": block.name, "input": block.input})
                    result = self._execute_tool(block.name, block.input)
                    self._tools_executed.append(block.name)
                    self.log_event("tool_result", {"tool": block.name, "result": str(result)[:500]})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=str),
                    })

            messages.append({"role": "user", "content": tool_results})

        return "Max iterations reached"

    # ── Abstract interface ─────────────────────────────────────

    @abstractmethod
    def run(self, input_contract: Any) -> Any:
        """Execute the agent's pipeline stage.  Must be implemented by subclasses."""

    @property
    def _tools_meta(self) -> dict:
        """Override in subclass to provide tool schemas."""
        return {}
