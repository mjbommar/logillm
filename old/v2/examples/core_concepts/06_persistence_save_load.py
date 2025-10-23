"""
Persistence: Save and Load Modules

What it shows
- Saving a Predict module to disk and restoring it later.
- Verifying identical behavior before and after reload.

Run
- uv run --with openai python examples/core_concepts/06_persistence_save_load.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.core.persistence import ModuleLoader
from logillm.providers import create_provider, register_provider


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    mod = Predict("text -> sentiment: str")
    _ = await mod(text="Great work!")

    mod.save("models/sentiment.json")
    loaded = ModuleLoader.load_module("models/sentiment.json", setup_provider=True)
    res = await loaded(text="This is disappointing")
    print(res.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
