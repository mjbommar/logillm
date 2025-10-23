from __future__ import annotations

import pytest

from logillm.core.callbacks import (
    CallbackType,
    ProviderErrorEvent,
    ProviderRequestEvent,
    clear_callbacks,
    register_global_callback,
)
from logillm.providers.mock import MockProvider


class _Collector:
    def __init__(self) -> None:
        self.events: list[tuple[CallbackType, object]] = []

    def on_provider_request(self, event: ProviderRequestEvent) -> None:
        self.events.append((CallbackType.PROVIDER_REQUEST, event))

    def on_provider_error(self, event: ProviderErrorEvent) -> None:
        self.events.append((CallbackType.PROVIDER_ERROR, event))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_provider_error_event_emitted_on_exception():
    clear_callbacks()
    coll = _Collector()
    register_global_callback(coll)

    # Force errors deterministically
    prov = MockProvider(response_text="ok", error_rate=1.0)
    with pytest.raises(Exception):
        await prov.complete(messages=[{"role": "user", "content": "Hi"}])

    kinds = [k for k, _ in coll.events]
    assert CallbackType.PROVIDER_REQUEST in kinds
    assert CallbackType.PROVIDER_ERROR in kinds


@pytest.mark.unit
@pytest.mark.asyncio
async def test_provider_clean_params_sets_benign_defaults():
    clear_callbacks()
    coll = _Collector()
    register_global_callback(coll)

    prov = MockProvider(response_text="ok")
    await prov.complete(messages=[{"role": "user", "content": "ping"}])

    # Check request parameters in the captured event
    req_events = [e for kind, e in coll.events if kind == CallbackType.PROVIDER_REQUEST]
    assert req_events, "expected at least one ProviderRequestEvent"
    params = req_events[-1].parameters
    assert params.get("temperature") == 0.2
    assert params.get("top_p") == 1.0
    assert params.get("max_tokens") == 256

