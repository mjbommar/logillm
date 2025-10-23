from __future__ import annotations

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.providers.mock import MockProvider

pytestmark = pytest.mark.unit


def test_predict_to_from_dict_roundtrip():
    provider = MockProvider(response_text="ok")
    p = Predict(parse_signature_string("q -> answer"), provider=provider, metadata={"m": 1})
    # Add a demo
    p.add_demo({"inputs": {"q": "1"}, "outputs": {"answer": "2"}, "score": 0.7})

    d = p.to_dict()
    assert d["adapter_type"] in {"chat", "json"}
    assert d["demos"][0]["inputs"]["q"] == "1"

    # From dict (provider not restored by design)
    p2 = Predict.from_dict({"signature": d["signature"], **d})
    assert isinstance(p2, Predict)
    assert len(p2.demo_manager.get_best()) == 1
    # Clear demos via method
    p2.clear_demos()
    assert len(p2.demo_manager.get_best()) == 0

    # Compile returns a copy with demos preserved
    compiled = p.compile()
    assert isinstance(compiled, Predict)
    assert len(compiled.demo_manager.get_best()) == 1
