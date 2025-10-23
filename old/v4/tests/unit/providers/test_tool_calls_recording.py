
from logillm.config.providers import BaseProviderConfig
from logillm.core.types import ProviderType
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


def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


def test_wrap_tools_for_recording_logs_calls():
    provider = DummyProvider(config=DummyConfig())

    coerced, log = provider._wrap_tools_for_recording([add])
    assert isinstance(log, list)
    assert len(coerced) == 1

    tool = coerced[0]

    # Use testing hook to access wrapped function and shared call log
    wrapped = getattr(tool, "_logillm_wrapped_fn", None)
    tlog = getattr(tool, "_logillm_call_log", None)
    assert callable(wrapped)
    assert tlog is log  # must be the same shared list

    res = wrapped(a=2, b=3)
    assert res == 5

    # Ensure a log entry was recorded
    assert len(log) >= 1
    entry = log[-1]
    assert entry.get("name") in ("add", "Tool")
    assert entry.get("args") == {"a": 2, "b": 3}
    # Either result or error should be present
    assert ("result" in entry) or ("error" in entry)
