"""
Quickstart: Tool-calling with Predict

Demonstrates adding a simple Python tool to a Predict program and letting
the model call it via function/tool calling. Requires a provider that
supports tool calling (e.g., OpenAI). Keys are read from .env automatically.

Usage:
  uv run python examples/quickstart_tools.py
"""

from __future__ import annotations

import asyncio

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat


def lookup_capital(country: str) -> str:
    mapping = {
        "france": "Paris",
        "spain": "Madrid",
        "germany": "Berlin",
        "italy": "Rome",
    }
    return mapping.get(country.strip().lower(), "Unknown")


class Capital(Signature):
    country: str = Input(description="Country name")
    capital: str = Output(description="Capital city")


async def main() -> None:
    system = (
        "You are a careful assistant. Always call the provided tool 'lookup_capital' "
        "to determine a country's capital. Do not guess. Return only the capital."
    )

    predict = Predict(
        Capital,
        adapter_format=AdapterFormat.JSON,
        tools=[lookup_capital],
        system_prompt=system,
        temperature=0.0,
        max_tokens=32,
    )

    res = await predict(country="France")
    print("success:", res.success)
    print("capital:", res.get_output("capital"))
    print("mode:", (res.metadata or {}).get("output_mode"))


if __name__ == "__main__":
    asyncio.run(main())

