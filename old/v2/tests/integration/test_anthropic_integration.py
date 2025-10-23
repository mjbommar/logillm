from __future__ import annotations

import os

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.providers import create_provider


@pytest.mark.integration
@pytest.mark.anthropic
@pytest.mark.asyncio
async def test_anthropic_basic_completion():
    # skip if API key missing (handled by conftest)
    model = os.environ.get("LOGILLM_TEST_ANTHROPIC_MODEL", "claude-3-haiku-20240307")
    provider = create_provider("anthropic", model=model)
    p = Predict(parse_signature_string("question -> answer"), provider=provider)
    res = await p(question="Respond 'ok' only")
    assert res.success is True
    assert isinstance(res.outputs, dict)
