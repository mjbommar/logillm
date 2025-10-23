from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List

import pytest

from logillm.core.callbacks import (
    CallbackType,
    ModuleEndEvent,
    ModuleStartEvent,
    ProviderRequestEvent,
    ProviderResponseEvent,
    clear_callbacks,
    register_global_callback,
)
from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.providers.mock import MockProvider


@dataclass
class Collector:
    events: List[Any] = field(default_factory=list)

    # Callback methods
    def on_module_start(self, event: ModuleStartEvent) -> None:
        self.events.append((CallbackType.MODULE_START, event))

    def on_module_end(self, event: ModuleEndEvent) -> None:
        self.events.append((CallbackType.MODULE_END, event))

    def on_provider_request(self, event: ProviderRequestEvent) -> None:
        self.events.append((CallbackType.PROVIDER_REQUEST, event))

    def on_provider_response(self, event: ProviderResponseEvent) -> None:
        self.events.append((CallbackType.PROVIDER_RESPONSE, event))


@pytest.mark.asyncio
async def test_callbacks_emitted_for_predict():
    clear_callbacks()
    coll = Collector()
    register_global_callback(coll)

    p = Predict(parse_signature_string("question -> answer"), provider=MockProvider(response_text="answer: ok"))
    res = await p(question="hello")
    assert res.success

    kinds = [k for k, _ in coll.events]
    assert CallbackType.MODULE_START in kinds
    assert CallbackType.MODULE_END in kinds
    assert CallbackType.PROVIDER_REQUEST in kinds
    assert CallbackType.PROVIDER_RESPONSE in kinds

