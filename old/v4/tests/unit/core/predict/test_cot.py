import asyncio

import pytest

from logillm.config.providers import BaseProviderConfig
from logillm.core.cot import ChainOfThought
from logillm.core.signatures import Input, Output, Signature
from logillm.core.types import Prediction, ProviderType
from logillm.providers.base import BaseProvider


class DummyConfig(BaseProviderConfig):
    provider_type: ProviderType = ProviderType.MOCK
    default_model: str = "dummy-model"


class DummyProvider(BaseProvider):
    def _init_provider_model(self, **kwargs):
        return None

    def _get_model(self, model_name: str | None = None):  # type: ignore[override]
        return object()

    def _get_model_info(self):  # type: ignore[override]
        return None

    async def _async_predict(self, *args, **kwargs) -> Prediction:  # type: ignore[override]
        signature = kwargs.get("signature")
        # Return reasoning + answer when requested
        outputs = {}
        try:
            out_fields = (
                signature.get_output_fields()
                if not isinstance(signature, type)
                else signature().get_output_fields()
            )  # type: ignore[attr-defined]
        except Exception:
            out_fields = {}
        if "reasoning" in out_fields:
            outputs["reasoning"] = "Because 2+2 = 4."
        if "answer" in out_fields:
            outputs["answer"] = 4
        return Prediction(outputs=outputs, success=True)


def make_provider() -> DummyProvider:
    return DummyProvider(config=DummyConfig())


@pytest.mark.unit
def test_chain_of_thought_adds_reasoning():
    class Math(Signature):
        question: str = Input("A math question")
        answer: int = Output("An integer answer")

    cot = ChainOfThought(Math, provider=make_provider())
    out = asyncio.get_event_loop().run_until_complete(cot(question="What is 2+2?"))
    assert out.success is True
    assert isinstance(out.reasoning, str)
    assert out.answer == 4
