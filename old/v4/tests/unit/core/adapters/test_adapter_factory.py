from logillm.core.adapters.factory import AdapterFactory
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat


class ConversationalSig(Signature):
    message: str = Input(description="User message")
    response: str = Output(description="Assistant response")


class MultiOutSig(Signature):
    text: str = Input(description="text")
    a: str = Output(description="a")
    b: str = Output(description="b")


class NestedOutSig(Signature):
    text: str = Input(description="text")
    items: list[dict[str, int]] = Output(description="nested")


def test_factory_prefers_chat_for_single_conversational():
    fmt = AdapterFactory.detect_best_format(ConversationalSig())
    assert fmt == AdapterFormat.CHAT


def test_factory_prefers_json_for_multi_output():
    fmt = AdapterFactory.detect_best_format(MultiOutSig())
    assert fmt == AdapterFormat.JSON


def test_factory_prefers_json_for_nested():
    fmt = AdapterFactory.detect_best_format(NestedOutSig())
    assert fmt == AdapterFormat.JSON
