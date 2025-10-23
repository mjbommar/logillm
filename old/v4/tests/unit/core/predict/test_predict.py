import asyncio
from typing import Any

import pytest

from logillm.config.providers import BaseProviderConfig
from logillm.core.predict import Predict
from logillm.core.signatures import Input, Output, Signature
from logillm.core.types import Prediction, ProviderType
from logillm.providers.base import BaseProvider


class DummyConfig(BaseProviderConfig):
    provider_type: ProviderType = ProviderType.MOCK
    default_model: str = "dummy-model"


class DummyProvider(BaseProvider):
    """A minimal provider that returns canned outputs for testing."""

    def _init_provider_model(self, **kwargs: Any) -> None:
        # No-op for tests
        return None

    def _get_model(self, model_name: str | None = None):  # type: ignore[override]
        return object()

    def _get_model_info(self):  # type: ignore[override]
        return None

    # Override async predict to avoid network
    async def _async_predict(self, *args, **kwargs) -> Prediction:  # type: ignore[override]
        signature = kwargs.get("signature")
        _ = kwargs.get("inputs") or {}
        # Echo back a simple response depending on signature shape
        outputs = {}
        if isinstance(signature, type) and issubclass(signature, Signature):
            # Assume single output named 'answer' if present
            try:
                out_fields = signature().get_output_fields()
            except Exception:
                out_fields = {}
            if "answer" in out_fields or True:
                outputs["answer"] = "ok"
        else:
            # Dynamic/instance signature: inspect output fields
            try:
                out_fields = signature.get_output_fields()  # type: ignore[attr-defined]
            except Exception:
                out_fields = {}
            if "answer" in out_fields:
                outputs["answer"] = "ok"
            else:
                outputs["response"] = "ok"
        return Prediction(outputs=outputs, success=True)


def make_provider() -> DummyProvider:
    cfg = DummyConfig()
    return DummyProvider(config=cfg)


@pytest.mark.unit
def test_predict_with_string_signature():
    predict = Predict("question -> answer", provider=make_provider())
    # Sync by default now!
    out = predict(question="hi")
    assert out.success is True
    assert out.answer == "ok"

@pytest.mark.unit
@pytest.mark.asyncio
async def test_predict_async_with_string_signature():
    predict = Predict("question -> answer", provider=make_provider())
    # Explicit async with .acall()
    out = await predict.acall(question="hi")
    assert out.success is True
    assert out.answer == "ok"


@pytest.mark.unit
def test_predict_with_class_signature_and_instructions():
    class QA(Signature):
        question: str = Input("A question")
        answer: str = Output("Answer")

    # with_instructions returns a new class
    QA2 = QA.with_instructions("Be concise")
    assert issubclass(QA2, Signature)

    predict = Predict(QA2, provider=make_provider())
    # Sync by default
    out = predict(question="hello")
    assert out.answer == "ok"


@pytest.mark.unit
def test_predict_with_instance_signature_and_with_instructions():
    class QA(Signature):
        question: str = Input("A question")
        answer: str = Output("Answer")

    p = Predict(QA, provider=make_provider()).with_instructions("Be helpful")
    # Sync by default
    out = p(question="test")
    assert out.answer == "ok"
