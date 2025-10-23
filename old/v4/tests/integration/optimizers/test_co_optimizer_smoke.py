import os

import pytest

from logillm.core.prompts.common import classification_json_instructions
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.compose import CoOptimizeConfig, CoOptimizer
from logillm.optimizers.simple import Objective
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Requires GEMINI_API_KEY or GOOGLE_API_KEY for Gemini",
)
async def test_co_optimizer_friendly_prompt_smoke():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )
    cfg = CoOptimizeConfig(
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        use_examples=False,
        use_instructions=True,
        use_hyperparams=True,
    )
    co = CoOptimizer(provider, SupportTicketClassification, cfg)
    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]
    instr = classification_json_instructions(["billing", "technical", "account", "general"])
    res = await co.optimize(
        dataset=dataset,
        instructions=instr,
        categories=["billing", "technical", "account", "general"],
    )
    assert isinstance(res["scores"].get("hyperparams"), float)
