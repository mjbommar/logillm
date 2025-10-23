import pytest

from logillm import Input, Output, Predict, Signature


class QA(Signature):
    question: str = Input(description="Question")
    answer: str = Output(description="Answer")


@pytest.mark.integration
@pytest.mark.requires_anthropic
@pytest.mark.asyncio
async def test_minimal_qa_anthropic():
    predict = Predict(QA, temperature=0.0, max_tokens=32)
    res = await predict(question="Say 'ok' in one word")
    assert res.success is True
    ans = res.get_output("answer")
    assert isinstance(ans, str) and len(ans) > 0


@pytest.mark.integration
@pytest.mark.requires_google
@pytest.mark.asyncio
async def test_minimal_qa_google():
    predict = Predict(QA, temperature=0.0, max_tokens=32)
    res = await predict(question="Say 'ok' in one word")
    assert res.success is True
    ans = res.get_output("answer")
    assert isinstance(ans, str) and len(ans) > 0
