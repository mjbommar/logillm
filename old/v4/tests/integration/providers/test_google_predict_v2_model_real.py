import os

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.providers.google import create_google_provider


class Echo(Signature):
    text: str = Input(description="Input text")
    reply: str = Output(description="Model reply")


@pytest.mark.integration
@pytest.mark.requires_google
@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
    reason="GEMINI_API_KEY/GOOGLE_API_KEY not set",
)
async def test_google_predict_with_v2_model_real():
    model = os.getenv("TEST_GEMINI_MODEL", "gemini-2.5-flash")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = create_google_provider(api_key=api_key, model=model)

    predict = Predict(
        Echo,
        provider=provider,
        adapter_format=AdapterFormat.JSON,
        temperature=0.0,
        max_tokens=4096,
        system_prompt="Reply with a concise echo of the input text.",
    )

    res = await predict(text="ok")
    assert res.success is True
    assert isinstance(res.get_output("reply"), str)
    assert "ok" in res.get_output("reply").lower()
