import pytest

from logillm.config.providers import BaseProviderConfig
from logillm.core.predict import Predict
from logillm.core.signatures import Signature
from logillm.core.types import Prediction, ProviderType
from logillm.providers.base import BaseProvider


class DummyConfig(BaseProviderConfig):
    provider_type: ProviderType = ProviderType.MOCK
    default_model: str = "dummy-model"


class DummyProvider(BaseProvider):  # type: ignore[override]
    def _init_provider_model(self, **kwargs):
        return None

    def _get_model(self, model_name: str | None = None):  # type: ignore[override]
        return object()

    def _get_model_info(self):  # type: ignore[override]
        return None

    async def _async_predict(self, *args, **kwargs) -> Prediction:  # type: ignore[override]
        inputs = kwargs.get("inputs") or {}
        q = inputs.get("question", "")
        return Prediction(outputs={"answer": f"echo:{q}"}, success=True)


class QA(Signature):
    question: str
    answer: str


@pytest.mark.asyncio
async def test_predict_batch_runs_concurrently():
    provider = DummyProvider(config=DummyConfig())
    predict = Predict(QA, provider=provider)
    items = [{"question": "a"}, {"question": "b"}]
    results = await predict.batch(items)
    assert [r.get_output("answer") for r in results] == ["echo:a", "echo:b"]
