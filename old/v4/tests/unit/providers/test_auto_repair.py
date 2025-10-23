from datetime import datetime, timezone

import pytest

from logillm.config.providers import BaseProviderConfig
from logillm.core.adapters.chat import ChatAdapter
from logillm.core.signatures.base import Signature
from logillm.core.types import ProviderType
from logillm.providers.base import BaseProvider


class DummyConfig(BaseProviderConfig):
    provider_type: ProviderType = ProviderType.MOCK
    default_model: str = "dummy"


class DummyProvider(BaseProvider):
    """Minimal provider to exercise _predict_single without network."""

    def _init_provider_model(self, **kwargs):
        return None

    def _get_model(self, model_name: str | None = None):
        # Not used by this test since we bypass _get_agent_with_adapter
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
    def __init__(self, payload: str):
        self._payload = payload

    async def run(self, *_args, **_kwargs):
        # Return an object compatible with provider expectations
        return ResultWrapper(self._payload)


class TwoFieldSig(Signature):
    # No explicit Input/Output markers to leverage defaults
    question: str
    first: str
    second: int


@pytest.mark.asyncio
async def test_forced_json_parse_repair_path():
    # Payload that would fail ChatAdapter structured parsing but contains valid JSON block
    payload = (
        "I think the answer is below.\n\n"  # Prose first
        '```json\n{\n  "first": "ok",\n  "second": 2\n}\n```\n'
    )

    # Build signature and adapter
    sig = TwoFieldSig()
    adapter = ChatAdapter(sig)
    validated_inputs = {"question": "test?"}
    msg = adapter.format_user_prompt(validated_inputs)

    # Provider and fake agent returning the payload above
    provider = DummyProvider(config=DummyConfig())
    agent = FakeAgent(payload)

    # Call the internal single-predict path directly
    pred = await provider._predict_single(
        agent=agent,
        message=msg,
        signature=TwoFieldSig,
        inputs=validated_inputs,
        adapter=adapter,
        start_time=datetime.now(timezone.utc),
        generation_params=None,
    )

    assert pred.success is True
    assert pred.outputs.get("first") == "ok"
    assert pred.outputs.get("second") == 2
    # Ensure repair metadata is present
    assert pred.metadata.get("repair_attempts") == 1
    assert pred.metadata.get("repair_strategy") == "forced_json_parse"
