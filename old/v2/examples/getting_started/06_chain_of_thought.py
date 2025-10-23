"""
First Program: Chain of Thought

What it shows
- A basic chain-of-thought style prompt to reason step-by-step.

Run
- uv run --with openai python examples/getting_started/06_chain_of_thought.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import ChainOfThought
from logillm.providers import create_provider, register_provider


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    cot = ChainOfThought("question -> answer: int")
    res = await cot(question="What is 15% of 80?")
    print("Reasoning:\n", res.reasoning)
    print("Answer:", res.answer)


if __name__ == "__main__":
    asyncio.run(main())
