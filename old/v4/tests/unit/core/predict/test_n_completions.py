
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
        # emit a distinct answer each call
        call_no = getattr(self, "_calls", 0)
        self._calls = call_no + 1
        return Prediction(outputs={"answer": f"ans_{call_no}"}, success=True)


class QA(Signature):
    question: str
    answer: str


@pytest.mark.asyncio
async def test_predict_n_completions():
    provider = DummyProvider(config=DummyConfig())
    predict = Predict(QA, provider=provider, n=3)
    out = await predict.acall(question="test?")
    assert out.success is True
    assert out.completions is not None
    assert len(out.completions) == 3
    assert {c["answer"] for c in out.completions} == {"ans_0", "ans_1", "ans_2"}
