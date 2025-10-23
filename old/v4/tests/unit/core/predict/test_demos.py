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
        adapter = kwargs.get("adapter")
        # Ensure examples were attached to the adapter's signature
        sig = getattr(adapter, "signature", None)
        examples = getattr(sig, "_examples", []) if sig is not None else []
        assert examples, "Predict demos were not attached to adapter signature"
        inputs = kwargs.get("inputs") or {}
        return Prediction(outputs={"answer": f"ok:{inputs.get('question', '')}"}, success=True)


class QA(Signature):
    question: str
    answer: str


@pytest.mark.asyncio
async def test_predict_with_demos_attaches_examples():
    provider = DummyProvider(config=DummyConfig())
    demos = [
        {"input": {"question": "What is 2+2?"}, "output": {"answer": "4"}},
        {"input": {"question": "What is 3+1?"}, "output": {"answer": "4"}},
    ]
    predict = Predict(QA, provider=provider, demos=demos)
    out = await predict.acall(question="ping")
    assert out.get_output("answer") == "ok:ping"
