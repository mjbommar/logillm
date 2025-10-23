import asyncio

from logillm.core.parallel import majority_of_n
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class QA(Signature):
    q: str = Input(description="question")
    a: str = Output(description="answer")


class _DummyPredict(Predict):
    async def __call__(self, /, **inputs):  # type: ignore[override]
        # Simulate slightly varying outputs, but mostly "yes"
        if inputs.get("q") == "stable":
            return type("P", (), {"outputs": {"a": "yes"}})()
        # Alternate values deterministically by position in event loop tasks
        global _counter
        try:
            _counter += 1
        except NameError:
            _counter = 0
        val = "yes" if _counter % 2 == 0 else "no"
        return type("P", (), {"outputs": {"a": val}})()


def test_majority_of_n_stable():
    p = _DummyPredict(QA)
    agg = asyncio.run(majority_of_n(p, n=3, q="stable"))
    assert agg.outputs["a"] == "yes"


def test_majority_of_n_varying():
    p = _DummyPredict(QA)
    agg = asyncio.run(majority_of_n(p, n=5, q="vary"))
    assert agg.outputs["a"] in ("yes", "no")
    # Majority should be present among completions
    values = [c["a"] for c in agg.metadata.get("completions", [])]
    assert values.count(agg.outputs["a"]) >= 1
