import asyncio
import os

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures import Input, Output, Signature

requires_key = pytest.mark.skipif(
    not (
        os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("GOOGLE_API_KEY")
    ),
    reason="No provider API key found in environment",
)


@pytest.mark.integration
@requires_key
def test_predict_integration_minimal():
    # Minimal 5-10 line quickstart parity
    predict = Predict("question -> answer")
    out = asyncio.run(predict(question="What is 2+2?"))
    assert out.success is True
    # We do not assert specific content to avoid provider variance
    assert isinstance(out.get_output("answer", ""), str)


@pytest.mark.integration
@requires_key
def test_predict_integration_with_class_signature_and_instructions():
    class SupportTicket(Signature):
        text: str = Input("The customer's message")
        category: str = Output("One of: billing, technical, general")

    SupportTicketGuided = SupportTicket.with_instructions("Classify the message into a category.")
    predict = Predict(SupportTicketGuided)
    out = asyncio.run(predict(text="My internet is down since yesterday."))
    assert out.success is True
    assert isinstance(out.get_output("category", ""), str)
