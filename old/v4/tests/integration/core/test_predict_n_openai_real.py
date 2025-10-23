import os

import pytest

from logillm.core.predict import Predict

requires_openai = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY",
)


@pytest.mark.integration
@requires_openai
@pytest.mark.asyncio
async def test_predict_n_completions_openai_real():
    predict = Predict("question -> answer", n=2)
    out = await predict(question="Name a prime number less than 20. Respond with just the number.")
    assert out.success is True
    assert out.completions is not None
    assert len(out.completions) == 2
    assert isinstance(out.get_output("answer", ""), str)
