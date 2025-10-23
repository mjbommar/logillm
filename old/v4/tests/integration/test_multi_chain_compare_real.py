import pytest

from logillm.core.compare import best_of_chains
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class ListLangs(Signature):
    prompt: str = Input(description="instruction")
    result: str = Output(description="answer")


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_best_of_chains_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()

    base = Predict(ListLangs, provider=provider, temperature=0.2)
    # Two styles of instruction
    p1 = base.with_instructions("List exactly 3 programming languages, comma-separated.")
    p2 = base.with_instructions(
        "Name three beginner-friendly programming languages, separated by commas."
    )

    def score(outputs):
        text = (outputs or {}).get("result", "")
        items = [x.strip() for x in text.replace("\n", ",").split(",") if x.strip()]
        return float(len(items))

    winner, _ = await best_of_chains(
        [p1, p2],
        inputs={"prompt": "List three beginner-friendly programming languages."},
        score_fn=score,
    )
    assert winner.success
    assert len([x for x in winner.result.replace("\n", ",").split(",") if x.strip()]) >= 3
