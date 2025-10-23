import pytest

from logillm.core.aggregation import majority
from logillm.core.predict import Predict
from logillm.core.signatures.factory import create_signature


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_majority_vote_over_multiple_runs_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()

    # Simple, deterministic math question
    sig = create_signature("question -> answer")
    predict = Predict(sig, provider=provider, temperature=0.0)

    # Collect multiple completions via repeated runs
    completions = []
    for _ in range(3):
        out = await predict(question="What is 1 + 1?")
        completions.append(
            {"answer": out.outputs.get("answer") or out.outputs.get("result") or out.answer}
        )

    agg = majority(completions)
    assert agg.success is True
    # Most models should agree on "2"
    assert str(agg.outputs.get("answer")).strip().startswith("2")
