import os

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.prompt.instruction import (
    PromptInstructionOptimizer,
    PromptOptimizationConfig,
)
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Requires GEMINI_API_KEY or GOOGLE_API_KEY for Gemini",
)
async def test_instruction_families_reasoning_and_clarify():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]
    cfg = PromptOptimizationConfig(
        adapter_format=AdapterFormat.JSON, max_trials=2, families=("reasoning",)
    )
    opt = PromptInstructionOptimizer(
        provider, SupportTicketClassification, ["billing", "technical", "account", "general"], cfg
    )
    res = await opt.optimize(
        dataset, initial_instructions="Classify.", metric="accuracy", debug_print=False
    )
    assert isinstance(res.get("best_score"), float)
