from __future__ import annotations

import pytest

from logillm.core.adapters.base import BaseAdapter
from logillm.core.signatures import make_signature

pytestmark = pytest.mark.unit


class MiniAdapter(BaseAdapter):
    def format_prompt(self, signature, inputs: dict, demos=None):
        return "hello"

    def parse_response(self, signature, response: str):
        return {"output": response}


def test_base_adapter_format_injects_system():
    sig = make_signature("x -> y", instructions="do x")
    a = MiniAdapter()
    msgs = a.format(sig, {"x": 1})
    assert msgs[0]["role"] == "system" and "do x" in msgs[0]["content"]
    assert msgs[-1]["role"] == "user"


def test_base_adapter_validate_output():
    sig = make_signature("x -> y")
    a = MiniAdapter()
    ok, err = a.validate_output(sig, {"y": 1})
    assert ok and err is None
    ok2, err2 = a.validate_output(sig, {"z": 1})
    assert not ok2 and "Missing" in err2


def test_base_adapter_provider_kwargs_default():
    a = MiniAdapter()
    assert a.provider_kwargs(signature=None, inputs={}, demos=None, provider=None) == {}
