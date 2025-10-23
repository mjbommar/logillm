import dataclasses
from typing import Any

from logillm import llm
from logillm.config.providers import BaseProviderConfig
from logillm.core.signatures.base import Signature
from logillm.core.types import Prediction, ProviderType
from logillm.providers.base import BaseProvider


class _DummyConfig(BaseProviderConfig):
    provider_type: ProviderType = ProviderType.MOCK
    default_model: str = "dummy"


class _DummyProvider(BaseProvider):  # type: ignore[override]
    def _init_provider_model(self, **kwargs):
        return None

    def _get_model(self, model_name: str | None = None):  # type: ignore[override]
        return object()

    def _get_model_info(self):  # type: ignore[override]
        return None

    async def _async_predict(self, *args, **kwargs):  # type: ignore[override]
        signature: type[Signature] = kwargs.get("signature") or (args[0] if args else None)
        inputs: dict[str, Any] | None = kwargs.get("inputs")
        # Build a trivial response by examining expected output fields
        sig_instance = signature() if isinstance(signature, type) else signature
        outputs: dict[str, Any] = {}
        out_fields = sig_instance.get_output_fields()
        # Simple heuristics for field names commonly used by llm.*
        for name in out_fields.keys():
            if name in ("text", "answer"):
                # Echo back input content where possible
                source = (
                    (inputs or {}).get("prompt")
                    or (inputs or {}).get("task")
                    or (inputs or {}).get("text")
                )
                outputs[name] = f"echo: {source}" if source else "ok"
            elif name == "label":
                outputs[name] = "positive"
            elif name == "confidence":
                outputs[name] = 0.9
            else:
                outputs[name] = "ok"
        return Prediction(success=True, outputs=outputs)


def _dummy_provider() -> _DummyProvider:
    return _DummyProvider(config=_DummyConfig())


def test_llm_text_returns_string_by_default():
    provider = _dummy_provider()
    out = llm.text("Say hi", provider=provider)
    assert isinstance(out, str)
    assert out.startswith("echo:")


def test_llm_text_return_prediction_toggle():
    provider = _dummy_provider()
    pred = llm.text("Say hi", provider=provider, return_prediction=True)
    assert isinstance(pred, Prediction)
    assert pred.success is True
    assert pred.get_output("text").startswith("echo:")


def test_llm_explain_last_produces_summary():
    provider = _dummy_provider()
    _ = llm.text("Quick test", provider=provider)
    summary = llm.explain_last()
    assert isinstance(summary, str)
    assert "success:" in summary


@dataclasses.dataclass
class Person:
    name: str
    age: int


def test_llm_struct_with_dataclass_schema():
    provider = _dummy_provider()
    res = llm.struct("John is 30", schema=Person, provider=provider)
    # Without a real model, dummy provider can't infer types; ensure basic mapping works
    # The helper should try to instantiate Person; if it fails, it should return a dict
    assert isinstance(res, (Person, dict))


def test_llm_classify_returns_label_string():
    provider = _dummy_provider()
    label = llm.classify(
        "I love it", choices=["positive", "neutral", "negative"], provider=provider
    )
    assert isinstance(label, str)
    assert label in {"positive", "neutral", "negative"}


def test_llm_agent_returns_answer_string():
    provider = _dummy_provider()
    ans = llm.agent("What is 2+2?", provider=provider)
    assert isinstance(ans, str)
    assert ans.startswith("echo:")
