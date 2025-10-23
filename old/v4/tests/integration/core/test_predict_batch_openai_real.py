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
async def test_predict_batch_openai_real():
    predict = Predict("question -> answer")
    results = await predict.batch(
        [
            {"question": "Output the word 'alpha' exactly."},
            {"question": "Output the word 'beta' exactly."},
        ]
    )
    assert len(results) == 2
    a = str(results[0].get_output("answer", "")).strip().lower()
    b = str(results[1].get_output("answer", "")).strip().lower()
    assert "alpha" in a
    assert "beta" in b
