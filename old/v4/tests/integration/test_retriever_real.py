import pytest

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.retrievers import SimpleRetriever


class QAWithContext(Signature):
    question: str = Input(description="Question")
    context: str = Input(description="Helpful context")
    answer: str = Output(description="Answer")


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_retriever_with_fewshot_context_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    corpus = [
        {"id": "1", "text": "Paris is the capital of France."},
        {"id": "2", "text": "Berlin is the capital of Germany."},
        {"id": "3", "text": "Madrid is the capital of Spain."},
    ]
    r = SimpleRetriever(corpus)
    q = "What is the capital of France?"
    top = r.search(q, k=1)[0]
    predict = Predict(QAWithContext, provider=provider, temperature=0.0)
    out = await predict(question=q, context=top.text)
    assert out.success
    assert "paris" in out.outputs.get("answer", "").lower()
