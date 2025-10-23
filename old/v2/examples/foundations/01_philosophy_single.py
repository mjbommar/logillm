"""
Foundations: Philosophy (Single)

What it shows
- The simplest Predict signature and why starting simple helps.

Run
- uv run --with openai python examples/foundations/01_philosophy_single.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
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
    result = await analyzer(text="I love this library")
    print(result.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
