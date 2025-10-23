"""
Summarization and Keywords

What it shows
- Returning a short summary and a set/list of keywords.

Run
- uv run --with openai python examples/getting_started/03_summary_keywords.py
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

    summarize = Predict("text -> summary: str, keywords: list[str]", adapter=JSONAdapter())
    res = await summarize(text="LogiLLM introduces structured meta‑prompting with adapters and optimization.")
    print("Summary:", res.summary)
    print("Keywords:", res.keywords)


if __name__ == "__main__":
    asyncio.run(main())
