"""
First Program: Customer Email Parser

What it shows
- Extracting structured fields from an email-like message.

Run
- uv run --with openai python examples/getting_started/05_customer_email_parser.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL
"""
import asyncio
import os

from logillm.core.predict import Predict
from logillm.core.signatures import Signature, InputField, OutputField
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.providers import create_provider, register_provider


class CustomerEmail(Signature):
    """Classify and summarize customer email."""

    text: str = InputField(desc="Customer email body")
    category: str = OutputField(desc="One of: billing, sales, support, other")
    summary: str = OutputField(desc="One‑sentence summary")


enhanced = CustomerEmail.with_instructions(
    "You are an expert support agent. Be concise and precise."
)


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    classify = Predict(signature=enhanced, adapter=JSONAdapter())
    out = await classify(text="I think I was double‑charged last month.")
    print("Category:", out.category)
    print("Summary:", out.summary)


if __name__ == "__main__":
    asyncio.run(main())
