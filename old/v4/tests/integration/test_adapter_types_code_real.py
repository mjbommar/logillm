import pytest

from logillm.core.adapters.types import CodeArtifact
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class GenCode(Signature):
    task: str = Input(description="What to implement")
    code: CodeArtifact = Output(description="Code result")


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_code_type_parsing_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    predict = Predict(GenCode, provider=provider, temperature=0.0)

    out = await predict(task="Write a Python function add(a, b) returning their sum.")

    assert out.success
    assert isinstance(out.outputs.get("code"), CodeArtifact)
    assert "def" in out.outputs["code"].code or "lambda" in out.outputs["code"].code
