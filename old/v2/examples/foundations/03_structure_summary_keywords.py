"""
Foundations: Structure (Summary + Keywords)

What it shows
- Advancing toward structured outputs with lists and strings via JSONAdapter.

Run
- uv run --with openai python examples/foundations/03_structure_summary_keywords.py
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
    print(res.summary)
    print(res.keywords)


if __name__ == "__main__":
    asyncio.run(main())
