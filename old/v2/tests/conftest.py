"""Shared pytest configuration and fixtures for the new test suite.

This test suite focuses on logillm/core/ functionality with both unit and
integration coverage. Integration tests are marked and will be skipped if
provider API keys are not set in the environment.
"""

from __future__ import annotations

import os
import pytest
from tests.fixtures.mock_components import (
    mock_signature_simple,  # re-export fixtures for global availability
    mock_signature_structured,
)


@pytest.fixture(autouse=True)
def _isolate_env_and_context(monkeypatch: pytest.MonkeyPatch):
    """Default isolation for environment leakage between tests.

    - Unset default provider envs so unit tests start clean.
    - Clear debug env.
    """
    for var in [
        "LOGILLM_DEFAULT_PROVIDER",
        "LOGILLM_DEFAULT_MODEL",
        "LOGILLM_DEBUG",
        "LOGILLM_MODEL_CAPABILITIES",
        "LOGILLM_OPENAI_PRICING",
    ]:
        monkeypatch.delenv(var, raising=False)
    yield


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip integration/provider tests when API keys are missing.

    Marks tests with @pytest.mark.openai or @pytest.mark.anthropic as skipped if
    the corresponding OPENAI_API_KEY or ANTHROPIC_API_KEY environment variable is not set.
    """
    for item in items:
        if "openai" in item.keywords and not os.environ.get("OPENAI_API_KEY"):
            item.add_marker(pytest.mark.skip(reason="OPENAI_API_KEY not set"))
        if "anthropic" in item.keywords and not os.environ.get("ANTHROPIC_API_KEY"):
            item.add_marker(pytest.mark.skip(reason="ANTHROPIC_API_KEY not set"))
