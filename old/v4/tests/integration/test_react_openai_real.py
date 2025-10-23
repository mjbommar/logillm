import pytest

from logillm.core.react import ReAct
from logillm.core.signatures.base import Signature


def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the product."""
    return a * b


class QA(Signature):
    question: str
    answer: str


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_react_iterative_openai_real():
    react = ReAct(QA, tools=[multiply], max_iters=5)
    out = await react(question="What is 12 times 7? Provide only the number.")
    assert out.success is True
    ans = str(out.get_output("answer", "")).strip()
    assert "84" in ans
