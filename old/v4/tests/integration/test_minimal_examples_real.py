import pytest

from logillm import Input, Output, Predict, Signature


class QA(Signature):
    question: str = Input(description="Question")
    answer: str = Output(description="Answer")


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_minimal_qa_openai():
    predict = Predict(QA, temperature=0.0, max_tokens=32)
    res = await predict(question="Say 'ok' in one word")
    assert res.success is True
    ans = res.get_output("answer")
    assert isinstance(ans, str)
    assert len(ans) > 0


class ExtractFacts(Signature):
    text: str = Input(description="Raw text")
    entity: str = Output(description="Entity identified")
    category: str = Output(description="Entity category")
    confidence: float = Output(description="Confidence in [0,1]")


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_minimal_typed_extractor_openai():
    predict = Predict(ExtractFacts, temperature=0.0, max_tokens=64)
    text = (
        "OpenAI, a leading AI research company, released new models in 2025."
        " Analysts expect continued growth across products."
    )
    res = await predict(text=text)
    assert res.success is True
    assert isinstance(res.get_output("entity"), str)
    assert isinstance(res.get_output("category"), str)
    conf = res.get_output("confidence")
    assert isinstance(conf, (int, float))
    # Ensure telemetry exists
    md = res.metadata or {}
    assert md.get("output_mode") in ("native", "tool", "prompted")
