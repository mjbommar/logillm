import os

import pytest

from logillm.core.parallel import Parallel
from logillm.core.predict import Predict

requires_openai = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY",
)


@pytest.mark.integration
@requires_openai
@pytest.mark.asyncio
async def test_parallel_openai_predict_pairs():
    predict = Predict("question -> answer")
    par = Parallel(concurrency=2)

    pairs = [
        (predict, {"question": "Output the word 'alpha' exactly."}),
        (predict, {"question": "Output the word 'beta' exactly."}),
    ]

    results = await par.run(pairs)
    assert len(results) == 2
    a = str(results[0].get_output("answer", "")).strip().lower()
    b = str(results[1].get_output("answer", "")).strip().lower()
    assert "alpha" in a
    assert "beta" in b
