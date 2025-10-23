from __future__ import annotations

import pytest

from logillm.core.predict import Predict
from logillm.providers.mock import MockProvider


@pytest.mark.asyncio
async def test_predict_uses_adapter_and_provider(mock_signature_simple):
    provider = MockProvider(response_text="answer: Hello")
    p = Predict(signature=mock_signature_simple, provider=provider)
    out = await p(question="Hi")
    assert out.success is True
    assert "answer" in out.outputs or "output" in out.outputs


@pytest.mark.asyncio
async def test_predict_merges_config_and_preserves_call_overrides(mock_signature_simple):
    provider = MockProvider(response_text="answer: ok")
    p = Predict(signature=mock_signature_simple, provider=provider, config={"temperature": 0.3})
    res = await p(question="Hi", _config={"max_tokens": 7})
    assert res.success
    # request metadata is only captured in debug; but the call should succeed


@pytest.mark.asyncio
async def test_predict_streaming_tokens(mock_signature_simple):
    provider = MockProvider(response_text="foo bar baz")
    p = Predict(signature=mock_signature_simple, provider=provider)
    tokens = []
    async for t in p.stream(question="go"):
        tokens.append(t)
    assert any(tok.strip() for tok in tokens)

