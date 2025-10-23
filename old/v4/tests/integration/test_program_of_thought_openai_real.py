import pytest

from logillm.core.program_of_thought import ProgramOfThought
from logillm.core.signatures.base import Signature


class MathQA(Signature):
    question: str
    answer: str


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_program_of_thought_openai_real():
    pot = ProgramOfThought(MathQA)
    pred = await pot(
        question="Sarah has 5 apples. She buys 7 more. How many apples now? Respond with just the number."
    )
    assert pred.success is True
    ans = str(pred.get_output("answer", "")).strip()
    assert "12" in ans
