"""
ExampleOptimizer quickstart: pick K few-shots and evaluate improvement.

Run: uv run python examples/simple-optimizers/01_examples.py
Requires: one of GEMINI_API_KEY/GOOGLE_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env
"""

import asyncio
import os
from typing import Any

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.core.prompts.common import classification_json_instructions
from logillm.optimizers.simple import ExampleOptimizer, Objective
from logillm.providers.factory import ProviderFactory
from logillm.providers.credentials import load_dotenv_if_missing


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def choose_provider():
    # Prefer Gemini/Google for speed/cost, else OpenAI, else Anthropic
    gk = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gk:
        return ProviderFactory.create_google(api_key=gk, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash"))
    ok = os.getenv("OPENAI_API_KEY")
    if ok:
        return ProviderFactory.create_openai(api_key=ok, model=os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini"))
    ak = os.getenv("ANTHROPIC_API_KEY")
    if ak:
        return ProviderFactory.create_anthropic(api_key=ak, model=os.getenv("LOGILLM_ANTHROPIC_MODEL", "claude-3-haiku"))
    raise RuntimeError("No provider API key found. Set GEMINI_API_KEY/GOOGLE_API_KEY or OPENAI_API_KEY or ANTHROPIC_API_KEY in .env")


async def main() -> None:
    load_dotenv_if_missing()
    provider = choose_provider()
    optimizer = ExampleOptimizer(provider, SupportTicketClassification, adapter_format=AdapterFormat.JSON, objective=Objective(metric="accuracy"))

    # Small labeled pool (with optional 'score') and dev set
    train_pool = [
        {"text": "Payment failed at checkout.", "category": "billing", "score": 0.9},
        {"text": "App crashes on upload.", "category": "technical", "score": 0.8},
        {"text": "Forgot my password.", "category": "account", "score": 0.7},
        {"text": "Do you have a phone number?", "category": "general", "score": 0.6},
    ]
    devset = [
        {"text": "Charge on card wrongly added", "category": "billing"},
        {"text": "Upload fails with error 500", "category": "technical"},
        {"text": "Need to reset my login", "category": "account"},
        {"text": "What is your email?", "category": "general"},
    ]

    res = await optimizer.optimize(
        train_pool=train_pool,
        dev_set=devset,
        K=3,
        strategy="select",
        proposal_strategy="topk",
        instructions=classification_json_instructions(["billing", "technical", "account", "general"]),
    )

    print("Best score:", round(res.best_score, 4))
    examples = res.best_config.get("examples", [])
    print(f"Selected {len(examples)} examples:")
    for i, ex in enumerate(examples, 1):
        print(f"  {i}. {ex['input']['text']} -> {ex['output']['category']}")


if __name__ == "__main__":
    asyncio.run(main())
