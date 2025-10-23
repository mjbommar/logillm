from __future__ import annotations

import json

from logillm.core.adapters import ChatAdapter, JSONAdapter
from logillm.core.signatures import make_signature


def test_json_adapter_provider_kwargs_emits_schema(mock_signature_structured):
    adapter = JSONAdapter()

    class _Prov:
        def supports_structured_output(self):
            return True

    kwargs = adapter.provider_kwargs(
        signature=mock_signature_structured, inputs={"question": "Q?"}, demos=[], provider=_Prov()
    )
    assert "response_format" in kwargs
    rf = kwargs["response_format"]
    assert rf.get("type") in {"json_schema", "json_object"}
    if rf.get("type") == "json_schema":
        schema = rf["json_schema"]["schema"]
        assert schema["type"] == "object"
        assert set(schema["properties"]) >= {"answer", "score", "tags"}


def test_json_adapter_parses_json_and_fills_missing(mock_signature_structured):
    adapter = JSONAdapter()
    # Response missing some fields
    response = json.dumps({"answer": "A", "score": 0.7})
    parsed = adapter.parse_response(mock_signature_structured, response)
    # Missing tags should be filled with default (list)
    assert parsed["answer"] == "A"
    assert parsed["score"] == 0.7
    assert "tags" in parsed


def test_chat_adapter_format_includes_instructions_and_fields():
    sig = make_signature("question -> answer", instructions="Do it")
    adapter = ChatAdapter()
    messages_or_prompt = adapter.format_prompt(sig, {"question": "Q"}, [])
    assert isinstance(messages_or_prompt, str) or isinstance(messages_or_prompt, list)
    text = messages_or_prompt if isinstance(messages_or_prompt, str) else json.dumps(messages_or_prompt)
    assert "Input fields" in text or "Task: Do it" in text


def test_chat_adapter_parses_bullet_list():
    sig = make_signature("prompt -> items:list[str]", instructions="List items")
    adapter = ChatAdapter()
    response = """
    items:
      - apple
      - banana
      - cherry
    """.strip()
    parsed = adapter.parse_response(sig, response)
    assert isinstance(parsed.get("items"), list)
    assert parsed["items"][0] == "apple"
