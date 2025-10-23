"""
InstructionOptimizer quickstart: mutate instructions for clarity/structure.

Run: uv run python examples/simple-optimizers/02_instructions.py
Requires: one of GEMINI_API_KEY/GOOGLE_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env
"""

import asyncio
import os

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.core.prompts.common import classification_json_instructions
from logillm.optimizers.simple import InstructionOptimizer, Objective
from logillm.providers.factory import ProviderFactory
from logillm.providers.credentials import load_dotenv_if_missing


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def choose_provider():
    gk = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gk:
        return ProviderFactory.create_google(api_key=gk, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash"))
    ok = os.getenv("OPENAI_API_KEY")
    if ok:
        return ProviderFactory.create_openai(api_key=ok, model=os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini"))
    ak = os.getenv("ANTHROPIC_API_KEY")
    if ak:
        return ProviderFactory.create_anthropic(api_key=ak, model=os.getenv("LOGILLM_ANTHROPIC_MODEL", "claude-3-haiku"))
    raise RuntimeError("No provider API key found. Configure your .env.")


async def main() -> None:
    load_dotenv_if_missing()
    provider = choose_provider()
    categories = ["billing", "technical", "account", "general"]
    opt = InstructionOptimizer(provider, SupportTicketClassification, categories=categories, adapter_format=AdapterFormat.JSON, objective=Objective(metric="accuracy"))

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]

    res = await opt.optimize(dataset, initial_instructions=classification_json_instructions(categories))

    print("Best score:", round(res.best_score, 4))
    print("Best instructions:\n", res.best_config.get("instructions"))


if __name__ == "__main__":
    asyncio.run(main())
