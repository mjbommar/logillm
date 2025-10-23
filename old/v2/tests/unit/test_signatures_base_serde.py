from __future__ import annotations

import pytest

from logillm.core.signatures import BaseSignature, FieldSpec
from logillm.core.types import FieldType

pytestmark = pytest.mark.unit


def test_base_signature_to_from_dict():
    in_fields = {
        "q": FieldSpec(name="q", field_type=FieldType.INPUT, python_type=str, description="Q", required=True),
    }
    out_fields = {
        "answer": FieldSpec(name="answer", field_type=FieldType.OUTPUT, python_type=str, description="A", required=True),
        "score": FieldSpec(name="score", field_type=FieldType.OUTPUT, python_type=float, description="S", required=False),
    }
    sig = BaseSignature(input_fields=in_fields, output_fields=out_fields, instructions="do it")
    d = sig.to_dict()
    sig2 = BaseSignature.from_dict(d)
    assert isinstance(sig2, BaseSignature)
    assert "q" in sig2.input_fields and "answer" in sig2.output_fields
    assert "BaseSignature(" in repr(sig2)
