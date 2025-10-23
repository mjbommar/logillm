"""
Error Handling Basics

What it shows
- Handling provider and parsing errors gracefully.
- Simple patterns for retries or fallbacks.

Run
- uv run --with openai python examples/core_concepts/07_error_handling.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.exceptions import ProviderError, ModuleError


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    mod = Predict("text -> sentiment: str")
    try:
        res = await mod(text="Try/catch example")
        print(res.sentiment)
    except ProviderError as e:
        print("Provider error:", e)
    except ModuleError as e:
        print("Module error:", e)


if __name__ == "__main__":
    asyncio.run(main())
