from logillm.core.adapters.chat import ChatAdapter
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class OneOutSig(Signature):
    text: str = Input(description="User text")
    result: str = Output(description="score (a+b)? [calc]")


def test_chat_natural_parsing_escapes_regex():
    """
    Natural parsing should escape regex metacharacters present in descriptions.
    """
    sig = OneOutSig()
    adapter = ChatAdapter(sig)

    # Model returns natural text referencing the description literally
    text = "my score (a+b)? [calc] is: 7"
    pred = adapter.parse_result(text, agent_result=None)

    assert pred.success is True
    assert pred.outputs.get("result") == "7"


class TwoOutSig(Signature):
    message: str = Input(description="User message")
    value: str = Output(description="Value (a+b)? [calc]")
    note: str = Output(description="Note with dots. and plus+sign")


def test_chat_defaults_to_delimited_for_multi_output():
    """
    When multiple outputs are present and no explicit override is provided,
    the adapter should prefer delimited structured output in the system prompt
    and parse delimited content reliably.
    """
    sig = TwoOutSig()
    adapter = ChatAdapter(sig)  # No explicit structured_output override

    sys_prompt = adapter.format_system_prompt()
    # Expect delimiter guidance and field scaffolding
    assert adapter.output_delimiter in sys_prompt
    assert "VALUE:" in sys_prompt and "NOTE:" in sys_prompt

    # Produce a delimited response and ensure it parses correctly
    content = f"""
    Some preamble...
    {adapter.output_delimiter}
    VALUE: 123
    NOTE: hello
    {adapter.output_delimiter}
    """.strip()

    pred = adapter.parse_result(content, agent_result=None)
    assert pred.success is True
    assert pred.outputs == {"value": "123", "note": "hello"}
    assert isinstance(pred.metadata.get("parse_time_ms"), int)


def test_chat_delimited_rejects_unknown_keys_when_validating():
    sig = TwoOutSig()
    adapter = ChatAdapter(sig, should_validate_outputs=True)

    content = f"""
    {adapter.output_delimiter}
    VALUE: 123
    NOTE: hello
    EXTRA: nope
    {adapter.output_delimiter}
    """.strip()

    pred = adapter.parse_result(content, agent_result=None)
    assert pred.success is False
    assert "Unexpected keys" in (pred.error or "")
