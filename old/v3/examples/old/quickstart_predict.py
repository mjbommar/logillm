"""
Quickstart: 5–10 line Predict example

This mirrors the simplicity of dspy/logillm v2 while using v3 primitives.

Usage:
  # Put your keys in .env (OPENAI_API_KEY, etc.) or export them
  uv run python examples/quickstart_predict.py
"""

from __future__ import annotations

import asyncio

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.providers.defaults import set_default


class QA(Signature):
    """Minimal Q&A signature"""
    question: str = Input(description="A question to answer")
    answer: str = Output(description="A concise answer")


async def main() -> None:
    # 1) Set a default provider once (env auto-detect still works without this)
    # set_default("openai", model="gpt-4o-mini")

    # 2) Create a simple predictor (adapter auto-selects JSON)
    predict = Predict(QA, temperature=0.0, max_tokens=32)

    # 3) Call it like a function
    res = await predict(question="What is the capital of France?")
    print("success:", res.success)
    print("answer:", res.get_output("answer"))
    print("mode:", (res.metadata or {}).get("output_mode"))


if __name__ == "__main__":
    asyncio.run(main())

