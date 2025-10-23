

from logillm.core.adapters.chat import ChatAdapter
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.core.adapters.types import (
    CitationSource,
    CodeArtifact,
    HistoryMessage,
)
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class CiteSig(Signature):
    question: str = Input(description="Question")
    citations: list[CitationSource] = Output(description="Sources")


class CodeSig(Signature):
    prompt: str = Input(description="Coding request")
    code: CodeArtifact = Output(description="Generated code")


def test_json_adapter_includes_type_guidance():
    adapter = JSONAdapter(CiteSig())
    sys = adapter.get_system_prompt()
    assert "Return citations" in sys
    assert "title" in sys and "url" in sys


def test_json_adapter_coerces_code_from_fenced_block():
    adapter = JSONAdapter(CodeSig())
    raw = {"code": """Here is code:\n```python\nprint('hi')\n```"""}
    pred = adapter.parse_result(raw, agent_result=None)
    assert pred.success
    assert isinstance(pred.outputs["code"], CodeArtifact)
    assert pred.outputs["code"].code.strip() == "print('hi')"
    assert pred.outputs["code"].language in ("python", None)


def test_chat_adapter_type_guidance_and_parse():
    class HistSig(Signature):
        instruction: str = Input(description="What to summarize")
        history: list[HistoryMessage] = Output(description="Conversation entries")

    adapter = ChatAdapter(HistSig())
    sys = adapter.get_system_prompt()
    assert "Return conversation" in sys
    # Simulate a simple delimited/NL reply and ensure coercion
    text = "User: hello\nAssistant: hi there\nSystem: note"
    pred = adapter.parse_result(text, agent_result=None)
    assert pred.success
    assert isinstance(pred.outputs.get("history"), list)
    assert pred.outputs["history"][0].role == "user"
