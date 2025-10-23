"""Shared mock utilities for unit tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from logillm.core.modules import Module
from logillm.core.types import Prediction, Usage
from logillm.providers.mock import MockProvider
from logillm.core.signatures import parse_signature_string, make_signature


@pytest.fixture()
def mock_signature_simple():
    """A simple signature with one input and one output."""
    return parse_signature_string("question -> answer")


@pytest.fixture()
def mock_signature_structured():
    """A structured signature with multiple output fields for adapters."""
    # Use string form to leverage built-in parsing of I/O roles
    sig = make_signature(
        "question -> answer, score:float, tags:list",
        instructions="Answer and score the question with tags",
    )
    return sig


class DummyStructuredProvider(MockProvider):
    """Mock provider that advertises structured output and function calling."""

    def supports_structured_output(self) -> bool:  # type: ignore[override]
        return True

    def supports_function_calling(self) -> bool:  # type: ignore[override]
        return True


@dataclass
class FlakyModule(Module):
    """Module that fails first N times, then succeeds returning a constant output."""

    # Accept core constructor pieces for Module, then our own controls
    signature: Any | None = None
    config: dict | None = None
    fail_times: int = 1
    calls: int = 0

    def __post_init__(self) -> None:
        # Initialize Module base
        Module.__init__(self, signature=self.signature, config=self.config)

    async def forward(self, **inputs: Any) -> Prediction:
        self.calls += 1
        if self.calls <= self.fail_times:
            # Simulate failure in forward
            raise RuntimeError("intentional failure")
        return Prediction(outputs={"output": inputs.get("text", "ok")}, success=True, usage=Usage())
