import os

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat, StructuredOutputMode
from logillm.providers.anthropic import create_anthropic_provider


class Echo(Signature):
    text: str = Input(description="Input text")
    response: str = Output(description="Model reply")


@pytest.mark.integration
@pytest.mark.requires_anthropic
@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
async def test_anthropic_predict_with_v2_model_real():
    model = os.getenv("TEST_ANTHROPIC_MODEL", "claude-3-haiku-20240307")
    api_key = os.environ["ANTHROPIC_API_KEY"]
    provider = create_anthropic_provider(api_key=api_key, model=model)

    predict = Predict(
        Echo,
        provider=provider,
        adapter_format=AdapterFormat.JSON,
        output_mode=StructuredOutputMode.PROMPTED,
        temperature=0.0,
        max_tokens=4096,
        system_prompt="Reply with a concise echo of the input text.",
    )

    res = await predict(text="ok")
    assert res.success is True
    assert isinstance(res.get_output("response"), str)
    assert "ok" in res.get_output("response").lower()
