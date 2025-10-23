import os

import pytest

from logillm.core.predict import Predict
from logillm.providers.defaults import clear_default, set_default


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    ),
    reason="No provider API key set; live integration disabled",
)
async def test_predict_uses_default_provider(monkeypatch):
    # Prefer OpenAI if present; otherwise Anthropic/Google based on env
    clear_default()
    # Select first available provider in env
    if os.getenv("OPENAI_API_KEY"):
        set_default("openai", model=os.getenv("TEST_OPENAI_MODEL", "gpt-4o-mini"))
    elif os.getenv("ANTHROPIC_API_KEY"):
        set_default("anthropic", model=os.getenv("TEST_ANTHROPIC_MODEL", "claude-4-sonnet"))
    else:
        set_default("google", model=os.getenv("TEST_GEMINI_MODEL", "gemini-2.5-flash"))

    # Simple run; this will actually call the provider
    predict = Predict("question -> answer", temperature=0.0, max_tokens=32)
    res = await predict(question="Say ok in one word")
    assert res.success is True
    assert isinstance(res.get_output("answer"), str)
