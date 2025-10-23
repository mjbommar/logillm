"""
Plan → Act Demo (minimal)

Generates a 2-step plan with OpenAI, then executes steps with Act tools.

Usage:
  export OPENAI_API_KEY=your_key
  uv run python examples/plan_then_act_demo.py --text "Your text here"
"""

from __future__ import annotations

import os
import argparse
import asyncio
from typing import Any, List, Dict
from pydantic import BaseModel

from logillm.core.modules.act import Act
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.providers.factory import ProviderFactory


class PlanStep(BaseModel):
    tool: str
    params: Dict[str, object] = {}


class PlanSig(Signature):
    task: str = Input(description="Task to plan")
    allowed_tools: List[str] = Input(description="Allowed tool names")
    steps: List[PlanStep] = Output(description="List of steps: {tool, params}")


class SummarizeSig(Signature):
    instructions: str = "Summarize in 3–5 crisp sentences."
    text: str = Input(description="Text to summarize")
    summary: str = Output(description="Concise summary")


def provider_from_env():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY")
    return ProviderFactory.create_openai(api_key=api_key, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


async def llm_summarize(text: str) -> str:
    pred = await provider.predict(SummarizeSig, text=text)
    if not getattr(pred, "success", False):
        raise RuntimeError(pred.error or "model error")
    return (pred.outputs or {}).get("summary", "")


def word_count(text: str) -> int:
    return len(text.split())


async def main() -> int:
    ap = argparse.ArgumentParser(description="Plan then Act demo")
    ap.add_argument("--text", required=True)
    args = ap.parse_args()

    global provider
    provider = provider_from_env()
    act = Act()

    # Register minimal tools
    act.register_function_as_tool("word_count", word_count, "Count words", {"text": {"required": True}})
    act.register_function_as_tool("llm_summarize", llm_summarize, "Summarize via OpenAI", {"text": {"required": True}})

    # Plan with explicit allowed tools
    system_prompt = (
        "You are a planner. Create exactly two steps using only these tools: "
        "word_count, llm_summarize. Format: steps=[{\"tool\":name, \"params\":{}}]."
    )
    plan = await provider.predict(
        PlanSig,
        task="Process the input text",
        allowed_tools=["word_count", "llm_summarize"],
        system_prompt=system_prompt,
    )
    if not getattr(plan, "success", False):
        print("Plan failed:", getattr(plan, "error", "unknown error"))
        tr = getattr(plan, "trace", None)
        if tr and getattr(tr, "error", None):
            print("Trace:", tr.error)
        return 1
    steps = (plan.outputs or {}).get("steps", [])
    if not steps:
        print("No steps returned; using default plan: word_count -> llm_summarize")
        steps = [
            {"tool": "word_count", "params": {}},
            {"tool": "llm_summarize", "params": {}},
        ]
    print("Plan:")
    for s in steps:
        t = s.get("tool") if isinstance(s, dict) else getattr(s, "tool", None)
        print(" -", t)

    # Execute steps (inject text param where needed)
    for s in steps:
        tool = s.get("tool")
        params = s.get("params") or {}
        if "text" not in params: params["text"] = args.text
        result = await act.execute_action(tool or "", params, tool)
        print(f"\n{tool} ->", (result.output if result.success else f"error: {result.error}"))

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
