from __future__ import annotations

import os

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.providers import create_provider


@pytest.mark.integration
@pytest.mark.openai
@pytest.mark.asyncio
async def test_openai_basic_completion():
    # skip if API key missing (handled by conftest)
    model = os.environ.get("LOGILLM_TEST_OPENAI_MODEL", "gpt-4.1-mini")
    provider = create_provider("openai", model=model)
    p = Predict(parse_signature_string("question -> answer"), provider=provider)
    res = await p(question="Say 'ok' only")
    assert res.success is True
    assert isinstance(res.outputs, dict)


@pytest.mark.integration
@pytest.mark.openai
@pytest.mark.asyncio
async def test_openai_streaming():
    model = os.environ.get("LOGILLM_TEST_OPENAI_MODEL", "gpt-4.1-mini")
    provider = create_provider("openai", model=model)
    p = Predict(parse_signature_string("question -> answer"), provider=provider)
    chunks = []
    async for part in p.stream(question="Count to three."):
        chunks.append(part)
    assert len("".join(chunks)) > 0
