from __future__ import annotations

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.core.tools.base import Tool
from tests.fixtures.mock_components import DummyStructuredProvider


def test_predict_forwards_tool_schemas(monkeypatch):
    # Create a dummy tool with format_for_llm
    def add(a: int, b: int) -> int:
        return a + b

    tool = Tool(add)
    provider = DummyStructuredProvider(response_text="{\"result\":1}")
    sig = parse_signature_string("x -> result")
    p = Predict(signature=sig, provider=provider, config={})
    p.set_tools([tool])

    # Intercept provider.complete to inspect kwargs
    captured = {}

    async def _spy(messages, **kwargs):
        captured.update(kwargs)
        # call through to real implementation via complete (uses _complete_impl)
        return await provider.complete(messages, **kwargs)

    monkeypatch.setattr(provider, "complete_with_retry", _spy)

    # Run once synchronously
    res = p.call_sync(x="1 2")
    assert res.success
    assert "tools" in captured
    assert isinstance(captured["tools"], list)
    assert captured["tools"][0]["type"] == "function"

