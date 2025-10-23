import asyncio

from logillm.core.program import Program
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class QA(Signature):
    question: str = Input(description="q")
    answer: str = Output(description="a")


class _DummyPredictProgram(Program):
    async def call(self, /, **inputs):  # type: ignore[override]
        # single pass returning deterministic output
        return type("P", (), {"outputs": {"answer": "ok"}, "success": True})()


def test_program_with_instructions_interface():
    p = _DummyPredictProgram(QA).with_instructions("Be helpful")
    # Just ensure sync method exists for DX
    assert hasattr(p, "run")


def test_program_async_call_returns_prediction_like():
    p = _DummyPredictProgram(QA)
    out = asyncio.run(p.call(question="hi"))
    assert getattr(out, "success", True)
    assert out.outputs["answer"] == "ok"
