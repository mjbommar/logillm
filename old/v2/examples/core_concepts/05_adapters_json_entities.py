"""
JSON Adapter and Entities

What it shows
- Using the JSONAdapter to enforce structured outputs and typed entities.
- Simple end-to-end parse demonstrating entity extraction.

Run
- uv run --with openai python examples/core_concepts/05_adapters_json_entities.py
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

    mod = Predict("text -> entities: list[str], summary: str", adapter=JSONAdapter())
    res = await mod(text="Alice and Bob met Carol.")
    print(res.entities)
    print(res.summary)


if __name__ == "__main__":
    asyncio.run(main())
