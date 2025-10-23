"""
Provider Request/Response Event Logging

What it shows
- Subscribing to provider-level events for request/response tracing.
- Helpful for debugging prompts, parameters, and provider behavior.

Run
- uv run --with openai python examples/core_concepts/04_logging_provider_events.py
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
    # Include provider request/response details (messages truncated by the callback)
    manager.register(JSONLCallback("logs/provider_events.jsonl", include_module_events=False, include_provider_events=True))

    mod = Predict("text -> sentiment: str")
    res = await mod(text="Provider events logging test")
    print(res.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
