"""
Module Event Logging (JSONL)

What it shows
- Registering a JSONL logger for module-level predict events.
- Where to find the generated JSONL file and how to inspect it.

Run
- uv run --with openai python examples/core_concepts/03_logging_jsonl.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.core.jsonl_callback import JSONLCallback
from logillm.core.callbacks import CallbackManager
from logillm.providers import create_provider, register_provider


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    manager = CallbackManager()
    # Log module start/end events to JSONL
    manager.register(JSONLCallback("logs/module_events.jsonl", include_module_events=True))

    mod = Predict("text -> sentiment: str")
    res = await mod(text="Logging test")
    print(res.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
