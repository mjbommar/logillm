import os

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers import PromptInstructionOptimizer, PromptOptimizationConfig
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Requires GEMINI_API_KEY or GOOGLE_API_KEY for Gemini",
)
async def test_support_ticket_prompt_optimizer_gemini_smoke():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )

    cfg = PromptOptimizationConfig(adapter_format=AdapterFormat.JSON, max_trials=2)
    optimizer = PromptInstructionOptimizer(
        provider=provider,
        signature=SupportTicketClassification,
        categories=["billing", "technical", "account", "general"],
        config=cfg,
    )

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]

    res = await optimizer.optimize(
        dataset=dataset, metric="accuracy", initial_instructions="Label the support ticket."
    )

    # We don't assert a specific score, only that it ran and produced fields
    assert "best_instructions" in res
    assert "best_score" in res
    assert isinstance(res["best_instructions"], str)
