from __future__ import annotations

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.providers.mock import MockProvider


@pytest.mark.asyncio
async def test_validation_basic_mode_best_effort():
    sig = parse_signature_string("x:int -> y:str")
    p = Predict(signature=sig, provider=MockProvider(response_text="y: ok"))
    # invalid x should not raise in BASIC mode (default)
    res = await p(x="not_an_int")
    assert res.success is True


@pytest.mark.asyncio
async def test_validation_strict_raises():
    sig = parse_signature_string("x:int -> y:str")
    p = Predict(signature=sig, provider=MockProvider(response_text="y: ok"), config={"validation_level": "strict"})
    with pytest.raises(Exception):
        await p(x="not_an_int")

