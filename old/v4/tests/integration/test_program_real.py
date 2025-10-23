import pytest

from logillm.core.program import Program
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class QA(Signature):
    question: str = Input(description="q")
    answer: str = Output(description="a")


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_program_async_basic_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    prog = Program(QA, provider=provider).with_instructions("Be concise")
    out = await prog.call(question="What is 2 + 2?")
    assert out.success
    assert (
        "4" in (out.outputs.get("answer") or "")
        or "four" in (out.outputs.get("answer") or "").lower()
    )


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_program_majority_of_n_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    prog = Program(QA, provider=provider).with_instructions(
        "List exactly 3 animals, comma-separated."
    )
    out = await prog.call(question="", majority_n=3)
    assert out.success
    ans = out.outputs.get("answer", "")
    items = [x.strip() for x in ans.replace("\n", ",").split(",") if x.strip()]
    assert len(items) >= 3
