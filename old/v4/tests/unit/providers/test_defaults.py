

from logillm.providers.defaults import (
    clear_default,
    get_default,
    set_default,
    with_default_provider,
)


def test_set_get_clear_default(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    clear_default()
    assert get_default() is None

    # Using string provider should create a provider instance via env
    set_default("openai", model="gpt-4o-mini", generation_params={"temperature": 0.1})
    cfg = get_default()
    assert cfg is not None
    assert cfg.provider is not None
    assert getattr(cfg.provider, "model", None) in ("gpt-4o-mini", "gpt-4o-mini")
    assert cfg.generation_params.get("temperature") == 0.1

    clear_default()
    assert get_default() is None


def test_with_default_provider_context_restores(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    # Establish a baseline default
    clear_default()
    set_default("openai", model="gpt-4o-mini", generation_params={"temperature": 0.2})
    base = get_default()
    assert base is not None

    with with_default_provider(
        "openai", model="gpt-5-mini", generation_params={"temperature": 0.5}
    ):
        inner = get_default()
        assert inner is not None
        assert getattr(inner.provider, "model", None) == "gpt-5-mini"
        assert inner.generation_params.get("temperature") == 0.5

    # After context, restored
    after = get_default()
    assert after is not None
    assert getattr(after.provider, "model", None) == getattr(base.provider, "model", None)
    assert after.generation_params.get("temperature") == 0.2
