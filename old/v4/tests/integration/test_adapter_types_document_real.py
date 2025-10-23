import pytest

from logillm.core.adapters.types import DocumentChunk
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class SummDoc(Signature):
    text: str = Input(description="Text to split")
    document: list[DocumentChunk] = Output(description="Structured chunks")


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_document_type_parsing_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    predict = Predict(SummDoc, provider=provider, temperature=0.2)

    out = await predict(
        text="Python is a great language. It is popular for data science and web. Split into 2 chunks with headings: Intro and Details."
    )
    assert out.success
    chunks = out.outputs.get("document")
    assert isinstance(chunks, list) and len(chunks) >= 2
    assert any((c.heading or "").lower().startswith("intro") for c in chunks)
