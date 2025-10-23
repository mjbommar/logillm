"""
Quickstart: Multiple fields

What it shows
- Predict returning multiple structured fields from a single input.

Run
- uv run --with openai python examples/getting_started/02_quickstart_multi.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.providers import create_provider, register_provider


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    classify = Predict("text -> category: str, confidence: float", adapter=JSONAdapter())
    res = await classify(text="Please help with my billing.")
    print("Category:", res.category)
    print("Confidence:", res.confidence)


if __name__ == "__main__":
    asyncio.run(main())
