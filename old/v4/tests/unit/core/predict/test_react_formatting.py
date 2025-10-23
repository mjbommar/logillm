from logillm.core.react import ReAct
from logillm.core.signatures.base import Signature


class QA(Signature):
    question: str
    answer: str


def test_react_adapter_formatting_contains_values():
    react = ReAct(QA, tools=[])
    traj = {
        "thought_0": "I think",
        "tool_name_0": "add",
        "tool_args_0": {"a": 1, "b": 2},
        "observation_0": "3",
    }
    txt = react._format_trajectory(traj)
    # Ensure values are present (either adapter-based or fallback string)
    assert "I think" in txt
    assert "add" in txt
    assert "3" in txt
