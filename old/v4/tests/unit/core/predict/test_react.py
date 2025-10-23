import asyncio

import pytest

from logillm.config.providers import BaseProviderConfig
from logillm.core.react import ReAct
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
        # Always select 'add' with a=2, b=3
        return Prediction(
            outputs={
                "tool_selected": "add",
                "tool_parameters": {"a": 2, "b": 3},
                "expected_result": "5",
            },
            success=True,
        )


@pytest.mark.unit
def test_react_tool_selection_and_execution():
    provider = DummyProvider(config=DummyConfig())
    react = ReAct(provider=provider)

    def add(a: int, b: int) -> int:
        return a + b

    react.register_tool("add", add, "Add two integers")

    out = asyncio.get_event_loop().run_until_complete(react(action="Add a and b", a=2, b=3))

    assert out["success"] is True
    assert out["tool_used"] == "add"
    assert out["result"] == 5
