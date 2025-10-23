"""
First Program: Support Ticket Classifier

What it shows
- A small classifier mapping free text into a category.

Run
- uv run --with openai python examples/getting_started/04_support_ticket_classifier.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.core.signatures import Signature, InputField, OutputField
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.providers import create_provider, register_provider


class SupportTicket(Signature):
    """Analyze a customer support message."""

    text: str = InputField(desc="The customer's message")
    category: str = OutputField(desc="One of: billing, technical, general")
    priority: int = OutputField(desc="Priority 1 (low) to 5 (high)")
    entities: list[str] = OutputField(desc="Important entities in the message")


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    analyze = Predict(signature=SupportTicket, adapter=JSONAdapter())
    out = await analyze(text="My internet has been down for 2 days. Please help!")
    print("Category:", out.category)
    print("Priority:", out.priority)
    print("Entities:", out.entities)


if __name__ == "__main__":
    asyncio.run(main())
