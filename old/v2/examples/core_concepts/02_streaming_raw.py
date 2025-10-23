"""
Raw Streaming

What it shows
- Streaming raw tokens from the provider for a simple prompt.

Run
- uv run --with openai python examples/core_concepts/02_streaming_raw.py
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

    mod = Predict("prompt -> output: str")
    print("Streaming (partial tokens):")
    async for chunk in mod.stream(prompt="Write a haiku about structured prompts."):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
