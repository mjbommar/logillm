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
async def test_co_optimizer_rounds_smoke():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )

    categories = ["billing", "technical", "account", "general"]
    instr = classification_json_instructions(categories)

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]

    # Keep this test fast: focus on rounds for instruction step only.
    cfg = CoOptimizeConfig(
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        use_examples=False,
        use_instructions=True,
        use_hyperparams=False,
        beam_size=1,
        per_candidate_expansions=1,
        rounds=2,
        early_stopping_patience=1,
    )
    co = CoOptimizer(provider, SupportTicketClassification, cfg)
    res = await co.optimize(dataset=dataset, instructions=instr, categories=categories)

    # Basic sanity: present fields and numeric scores (instructions stage has score)
    assert isinstance(res["scores"].get("instructions"), float)
    assert isinstance(res.get("generation_params"), dict)
