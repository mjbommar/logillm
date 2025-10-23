
import pytest

from logillm.core.react import ReAct
from logillm.core.signatures.base import Signature
from logillm.core.types import Prediction


class QA(Signature):
    question: str
    answer: str


@pytest.mark.asyncio
async def test_react_argument_validation_monkeypatch():
    # Define a tool that requires both a and b
    def add(a: int, b: int) -> int:
        return a + b

    react = ReAct(QA, tools=[add], max_iters=2)

    # Monkeypatch planner to first return missing arg, then finish
    class StubPred:
        def __init__(self, outputs):
            self._o = outputs

        def get_output(self, k, d=None):
            return self._o.get(k, d)

    calls = {"n": 0}

    async def fake_planner(**kwargs):  # type: ignore[override]
        if calls["n"] == 0:
            calls["n"] += 1
            return StubPred(
                {
                    "next_thought": "let's add",
                    "next_tool_name": "add",
                    "next_tool_args": {"a": 2},  # missing b
                }
            )
        else:
            return StubPred(
                {
                    "next_thought": "done",
                    "next_tool_name": "finish",
                    "next_tool_args": {},
                }
            )

    async def fake_extract(**kwargs):  # type: ignore[override]
        return Prediction(outputs={"answer": "ok"}, success=True)

    # Replace internals
    react._planner = type("X", (), {"__call__": staticmethod(fake_planner)})()  # type: ignore[attr-defined]
    react._extract = type("Y", (), {"__call__": staticmethod(fake_extract)})()  # type: ignore[attr-defined]

    out = await react(question="sum")
    traj = out.metadata.get("react_trajectory", {})
    # Expect an Argument error observation
    assert any(
        "Missing required argument" in str(v)
        for k, v in traj.items()
        if str(k).startswith("observation_")
    )
