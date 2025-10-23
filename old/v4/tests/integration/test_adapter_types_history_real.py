import pytest

from logillm.core.adapters.types import HistoryMessage
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class SummHist(Signature):
    prompt: str = Input(description="Instruction")
    history: list[HistoryMessage] = Output(description="Chat history")


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_history_type_parsing_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    predict = Predict(SummHist, provider=provider, temperature=0.2)

    out = await predict(
        prompt="Create a short 2-message conversation between a user and assistant about learning Python."
    )
    assert out.success
    hist = out.outputs.get("history")
    assert isinstance(hist, list) and len(hist) >= 2
    roles = {m.role for m in hist}
    assert "user" in roles and "assistant" in roles
