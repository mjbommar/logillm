import os

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.providers.openai import create_openai_provider


class Echo(Signature):
    text: str = Input(description="Input text")
    reply: str = Output(description="Model reply")


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
async def test_openai_predict_with_v2_model_real():
    model = os.getenv("TEST_OPENAI_MODEL", "gpt-4.1-mini")
    api_key = os.environ["OPENAI_API_KEY"]
    provider = create_openai_provider(api_key=api_key, model=model)

    # Keep it minimal and deterministic
    predict = Predict(
        Echo,
        provider=provider,
        adapter_format=AdapterFormat.JSON,
        temperature=0.0,
        max_tokens=16,
        system_prompt="Reply with a concise echo of the input text.",
    )

    res = await predict(text="ok")
    assert res.success is True
    assert isinstance(res.get_output("reply"), str)
    assert "ok" in res.get_output("reply").lower()
