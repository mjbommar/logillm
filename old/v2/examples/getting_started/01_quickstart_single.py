"""
Quickstart: Single input

What it shows
- Smallest Predict example: a single input → single field output.

Run
- uv run --with openai python examples/getting_started/01_quickstart_single.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL (default gpt-4.1-nano)
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    analyzer = Predict("text -> sentiment: str")
    result = await analyzer(text="I love this new release!")
    print("Sentiment:", result.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
