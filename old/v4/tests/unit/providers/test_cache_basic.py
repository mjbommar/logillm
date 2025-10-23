import pytest

from logillm.config.providers import BaseProviderConfig, ProviderType
from logillm.core.signatures.base import Signature
from logillm.core.types import AdapterFormat, Prediction
from logillm.providers.base import BaseProvider


class DummyConfig(BaseProviderConfig):
    provider_type: ProviderType = ProviderType.MOCK
    default_model: str = "dummy"


class DummyProvider(BaseProvider):
    def __init__(self):
        super().__init__(config=DummyConfig(), model="dummy")
        self.calls = 0

    def _init_provider_model(self, **kwargs):
        return None

    def _get_model(self, model_name: str | None = None):
        return object()

    def supports_structured_output(self) -> bool:
        return False

    def supports_function_calling(self) -> bool:
        return False

    def _get_model_info(self):
        return None

    async def _predict_single(self, *args, **kwargs):
        self.calls += 1
        return Prediction(outputs={"answer": f"ok-{self.calls}"}, success=True)


class Q(Signature):
    question: str
    answer: str


@pytest.mark.asyncio
async def test_cache_hit_and_miss(monkeypatch):
    p = DummyProvider()
    # Avoid creating real Agent
    monkeypatch.setattr(p, "_get_agent_with_adapter", lambda **kwargs: object())

    class MinimalAdapter:
        def __init__(self):
            self.adapter_format = AdapterFormat.JSON

        def validate_inputs(self, inputs):
            return inputs

        def get_system_prompt(self):
            return ""

        def format_user_prompt(self, inputs, **ctx):
            return str(inputs)

    # First call caches
    r1 = await p._async_predict(
        signature=Q,
        inputs={"question": "hi"},
        adapter=MinimalAdapter(),
        adapter_format=None,
        output_mode=None,
        system_prompt=None,
        tools=None,
        generation_params={"temperature": 0.0},
        use_cache=True,
    )
    assert r1.success is True
    assert r1.outputs["answer"] == "ok-1"
    assert (r1.metadata or {}).get("cache", {}).get("hit") is False

    # Second call should hit cache, not increment calls
    r2 = await p._async_predict(
        signature=Q,
        inputs={"question": "hi"},
        adapter=MinimalAdapter(),
        adapter_format=None,
        output_mode=None,
        system_prompt=None,
        tools=None,
        generation_params={"temperature": 0.0},
        use_cache=True,
    )
    assert r2.success is True
    assert r2.outputs["answer"] == "ok-1"
    assert (r2.metadata or {}).get("cache", {}).get("hit") is True
    assert p.calls == 1

    # Different input -> miss
    r3 = await p._async_predict(
        signature=Q,
        inputs={"question": "hello"},
        adapter=MinimalAdapter(),
        adapter_format=None,
        output_mode=None,
        system_prompt=None,
        tools=None,
        generation_params={"temperature": 0.0},
        use_cache=True,
    )
    assert r3.outputs["answer"] == "ok-2"
    assert (r3.metadata or {}).get("cache", {}).get("hit") is False
