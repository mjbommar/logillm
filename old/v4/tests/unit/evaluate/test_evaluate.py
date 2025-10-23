import asyncio

import pytest

from logillm.config.providers import BaseProviderConfig
from logillm.core.signatures import Input, Output, Signature
from logillm.core.types import AdapterFormat, Prediction, ProviderType
from logillm.evaluate.evaluate import Evaluate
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
        inputs = kwargs.get("inputs") or {}
        out = {}
        # Predict "positive" if 'good' in text, else 'negative'
        text = inputs.get("text", "") if isinstance(inputs, dict) else ""
        label = "positive" if "good" in str(text).lower() else "negative"
        out["category"] = label
        return Prediction(outputs=out, success=True)


@pytest.mark.unit
def test_evaluate_accuracy_simple():
    class Classify(Signature):
        text: str = Input("text")
        category: str = Output("category")

    provider = DummyProvider(config=DummyConfig())
    ev = Evaluate(Classify, provider=provider, adapter_format=AdapterFormat.JSON)
    dataset = [
        {"text": "This is good", "category": "positive"},
        {"text": "This is bad", "category": "negative"},
    ]
    result = asyncio.get_event_loop().run_until_complete(ev.run(dataset))
    assert 0.0 <= result["score"] <= 1.0
    assert result["metrics"]["accuracy"] == 1.0
