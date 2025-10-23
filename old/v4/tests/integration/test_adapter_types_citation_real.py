import pytest

from logillm.core.adapters.types import CitationSource
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class CiteQA(Signature):
    question: str = Input(description="Question with sources")
    citations: list[CitationSource] = Output(description="Sources of the answer")


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_citation_type_parsing_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    predict = Predict(CiteQA, provider=provider, temperature=0.2)

    out = await predict(question="What is the capital of France? Provide at least 1 source.")
    assert out.success
    cits = out.outputs.get("citations")
    assert isinstance(cits, list)
    assert len(cits) >= 1
    assert hasattr(cits[0], "title")
