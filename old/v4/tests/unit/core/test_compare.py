import asyncio

from logillm.core.compare import best_of_chains
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class List3(Signature):
    topic: str = Input(description="topic")
    items: str = Output(description="comma-separated list")


class _P1(Predict):
    async def __call__(self, /, **inputs):  # type: ignore[override]
        return type("P", (), {"outputs": {"items": "a, b, c"}, "metadata": {}})()


class _P2(Predict):
    async def __call__(self, /, **inputs):  # type: ignore[override]
        return type("P", (), {"outputs": {"items": "x, y"}, "metadata": {}})()


def test_best_of_chains_picks_higher_score():
    p1 = _P1(List3)
    p2 = _P2(List3)
    winner, allp = asyncio.run(best_of_chains([p1, p2], inputs={"topic": "t"}))
    assert winner.outputs["items"] == "a, b, c"
    assert len(allp) == 2
