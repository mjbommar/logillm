from __future__ import annotations

import pytest

from logillm.core.signatures import parse_signature_string


def test_signature_parsing_and_validation_coercion_inputs():
    sig = parse_signature_string("x:int, y:float -> z:float, tags:list")
    validated = sig.validate_inputs(x="5", y="3.2")
    assert isinstance(validated["x"], int)
    assert isinstance(validated["y"], float)


def test_signature_validation_outputs_missing_raises():
    sig = parse_signature_string("q -> answer, score:float, tags:list")
    with pytest.raises(Exception):
        sig.validate_outputs(answer="ok")
