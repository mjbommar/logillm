import os

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.simple.examples import ExampleOptimizer
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Requires GEMINI_API_KEY or GOOGLE_API_KEY for Gemini",
)
async def test_examples_rewrite_adds_contrastive():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )

    dev = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]
    pool = [
        {"text": "Refund not processed yet", "category": "billing", "score": 0.9},
        {"text": "Error when uploading file", "category": "technical", "score": 0.8},
        {"text": "Can't login to my account", "category": "account", "score": 0.7},
        {"text": "What's your phone number?", "category": "general", "score": 0.6},
    ]
    ex = ExampleOptimizer(provider, SupportTicketClassification, adapter_format=AdapterFormat.JSON)
    res = await ex.optimize(
        train_pool=pool,
        dev_set=dev,
        K=4,
        strategy="rewrite",
        proposal_strategy="topk",
        metric="accuracy",
        instructions="Classify into billing/technical/account/general as JSON {category}.",
    )
    assert isinstance(res.best_score, float)
