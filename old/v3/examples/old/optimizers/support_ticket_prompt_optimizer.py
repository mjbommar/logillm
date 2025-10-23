from __future__ import annotations

import asyncio
import os
from typing import Any

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers import PromptInstructionOptimizer, PromptOptimizationConfig
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    """Simple classification signature for support tickets."""

    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


DATASET: list[dict[str, Any]] = [
    {"text": "I can't log into my account, it keeps saying password incorrect.", "category": "account"},
    {"text": "Please update my billing address and reissue the invoice.", "category": "billing"},
    {"text": "My internet speed is very slow since yesterday evening.", "category": "technical"},
    {"text": "How do I reset my password?", "category": "account"},
    {"text": "I was charged twice for last month.", "category": "billing"},
    {"text": "The app crashes when I try to upload a file.", "category": "technical"},
    {"text": "Where can I find the user guide?", "category": "general"},
    {"text": "Refund request: I cancelled but still got charged.", "category": "billing"},
    {"text": "Can you help me change my email on file?", "category": "account"},
    {"text": "Video calls drop frequently on stable wifi.", "category": "technical"},
    {"text": "How do I contact support by phone?", "category": "general"},
    {"text": "Payment failed: my card is valid but declined.", "category": "billing"},
    {"text": "Two-factor authentication not working after device change.", "category": "account"},
    {"text": "Error 500 appears when saving settings.", "category": "technical"},
    {"text": "Is there a discount for students?", "category": "general"},
    {"text": "Please close my account permanently.", "category": "account"},
    {"text": "Invoice missing for April.", "category": "billing"},
    {"text": "Notifications not received on Android.", "category": "technical"},
    {"text": "What's the status of my feature request?", "category": "general"},
    {"text": "Upgrade my plan to Pro and confirm bill.", "category": "billing"},
]


async def main() -> None:
    # Choose a fast, cheap model for interactive testing
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        print("Set GOOGLE_API_KEY to run the integration example with Gemini.")
        return

    provider = ProviderFactory.create_google(api_key=google_api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash"))

    cfg = PromptOptimizationConfig(adapter_format=AdapterFormat.JSON, max_trials=2)
    optimizer = PromptInstructionOptimizer(
        provider=provider,
        signature=SupportTicketClassification,
        categories=["billing", "technical", "account", "general"],
        config=cfg,
    )

    result = await optimizer.optimize(dataset=DATASET, metric="accuracy", initial_instructions="Label the support ticket.")

    print("\nBest score:", result["best_score"])
    print("Best instructions:\n", result["best_instructions"]) 


if __name__ == "__main__":
    asyncio.run(main())

