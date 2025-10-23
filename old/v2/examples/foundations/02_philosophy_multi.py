"""
Foundations: Philosophy (Multi)

What it shows
- A step up from single-field: multiple outputs and JSONAdapter.

Run
- uv run --with openai python examples/foundations/02_philosophy_multi.py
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

    classifier = Predict("text -> category: str, confidence: float", adapter=JSONAdapter())
    result = await classifier(text="Please help with my billing.")
    print(result.category)
    print(result.confidence)


if __name__ == "__main__":
    asyncio.run(main())
