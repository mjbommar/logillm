import os

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.simple import ExampleOptimizer
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Requires GEMINI_API_KEY or GOOGLE_API_KEY for Gemini",
)
async def test_simple_example_optimizer_gemini_smoke():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )

    optimizer = ExampleOptimizer(
        provider, SupportTicketClassification, adapter_format=AdapterFormat.JSON
    )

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
        K=2,
        strategy="select",
        proposal_strategy="topk",
        instructions="Classify the ticket.",
    )

    assert isinstance(res.best_score, float)
    assert "examples" in res.best_config
    assert len(res.best_config["examples"]) == 2
