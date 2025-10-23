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
async def test_predict_with_demos_openai_real():
    demos = [
        {"input": {"question": "Translate 'hola' to English"}, "output": {"answer": "hello"}},
        {"input": {"question": "Translate 'bonjour' to English"}, "output": {"answer": "hello"}},
    ]
    predict = Predict("question -> answer", demos=demos)
    out = await predict(question="Output the word 'alpha' exactly.")
    # We don't assert demos influence the output; we assert the call succeeds and returns a string
    assert out.success is True
    assert isinstance(out.get_output("answer", ""), str)
