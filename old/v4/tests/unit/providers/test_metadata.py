
import pytest

from logillm.config.providers import BaseProviderConfig
from logillm.core.signatures.base import Signature
from logillm.core.types import AdapterFormat, ProviderType
from logillm.providers.base import BaseProvider


class DummyConfig(BaseProviderConfig):
    provider_type: ProviderType = ProviderType.MOCK
    default_model: str = "dummy"


class DummyProvider(BaseProvider):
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


class ResultWrapper:
    def __init__(self, output):
        self.output = output

    def usage(self):
        return None


class FakeAgent:
    def __init__(self, payload):
        self._payload = payload

    async def run(self, *_a, **_k):
        return ResultWrapper(self._payload)


class SimpleSig(Signature):
    text: str
    out: str


@pytest.mark.asyncio
async def test_metadata_includes_mode_and_provider(monkeypatch):
    provider = DummyProvider(config=DummyConfig())

    # Force using JSON adapter by specifying adapter_format
    # Monkeypatch agent creation to avoid network
    payload = {"out": "ok"}
    monkeypatch.setattr(provider, "_get_agent_with_adapter", lambda **kwargs: FakeAgent(payload))

    pred = await provider._async_predict(
        signature=SimpleSig,
        inputs={"text": "hello"},
        adapter=None,
        adapter_format=AdapterFormat.JSON,
        output_mode=None,
        system_prompt=None,
        tools=None,
        stream=False,
        generation_params={"temperature": 0.2},
    )

    assert pred.success is True
    md = pred.metadata or {}
    assert md.get("output_mode") in ("tool", "native", "prompted")
    assert md.get("provider") == ProviderType.MOCK.value
    assert md.get("model") == "dummy"
    assert md.get("adapter_name")
    assert md.get("adapter_format") == AdapterFormat.JSON.value
    # Mutations should include hyperparameters and possibly adapter format
    muts = md.get("mutations") or []
    assert any(m.get("type") == "ChangeHyperparameters" for m in muts)
