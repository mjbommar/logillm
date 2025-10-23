"""
Typed Extractor Example

Demonstrates typed Signature + Predict with structured outputs and quiet
auto-repair for robustness.

Usage:
  uv run python examples/typed_extractor.py
"""

from __future__ import annotations

import asyncio

from logillm import Input, Output, Predict, Signature


class ExtractFacts(Signature):
    text: str = Input(description="Raw text containing facts")
    entity: str = Output(description="Entity identified in the text")
    category: str = Output(description="Category of entity")
    confidence: float = Output(description="Confidence in [0,1]")


async def main() -> None:
    predict = Predict(ExtractFacts, temperature=0.0, max_tokens=64)
    text = (
        "OpenAI, a leading AI research company, released new models in 2025."
        " Analysts expect continued growth across products." 
    )
    res = await predict(text=text)
    print("entity:", res.get_output("entity"))
    print("category:", res.get_output("category"))
    print("confidence:", res.get_output("confidence"))
    print("mode:", (res.metadata or {}).get("output_mode"))


if __name__ == "__main__":
    asyncio.run(main())

