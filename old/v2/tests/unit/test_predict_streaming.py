from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.providers.mock import MockProvider


@pytest.mark.asyncio
async def test_predict_stream_and_progressive_stream():
    provider = MockProvider(response_text="one two three")
    p = Predict(parse_signature_string("q -> answer"), provider=provider)

    # Raw stream
    chunks = []
    async for c in p.stream(q="hi"):
        chunks.append(c)
    assert "".join(chunks).strip() == "one two three"

    # Progressive stream falls back to raw chunks
    chunks2 = []
    async for c in p.progressive_stream(q="hi"):
        chunks2.append(c)
    assert "".join(chunks2).strip() == "one two three"
