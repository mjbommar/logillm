from __future__ import annotations

import os

import pytest

from logillm.providers.registry import clear_registry, get_provider


@pytest.mark.integration
@pytest.mark.openai
def test_env_bootstrap_openai(monkeypatch):
    # Require key; if missing, the openai mark will be skipped by env in your setup
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    clear_registry()
    monkeypatch.delenv("LOGILLM_DEFAULT_PROVIDER", raising=False)
    # Model optional; rely on provider default
    monkeypatch.delenv("LOGILLM_DEFAULT_MODEL", raising=False)

    p = get_provider()  # Should bootstrap openai
    assert p.name == "openai"


@pytest.mark.integration
@pytest.mark.anthropic
def test_env_bootstrap_anthropic(monkeypatch):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")

    clear_registry()
    monkeypatch.delenv("LOGILLM_DEFAULT_PROVIDER", raising=False)
    monkeypatch.delenv("LOGILLM_DEFAULT_MODEL", raising=False)

    # Also ensure OPENAI_API_KEY is not overshadowing this test
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    p = get_provider()  # Should bootstrap anthropic
    assert p.name == "anthropic"

