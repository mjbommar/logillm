from __future__ import annotations

from logillm.providers.registry import (
    clear_registry,
    create_and_register_provider,
    create_provider,
    default_provider,
    get_provider,
    list_providers,
    register_provider,
    set_default_provider,
)


def test_registry_register_and_default():
    clear_registry()
    mock = create_provider("mock", model="m1")
    register_provider(mock, set_default=True)
    assert get_provider().name == "mock"
    assert "mock" in list_providers()


def test_registry_context_default():
    clear_registry()
    p1 = create_and_register_provider("mock", name="mock1", set_default=True, model="m1")
    p2 = create_and_register_provider("mock", name="mock2", model="m2")
    # Default points to the provider registered under name 'mock1'
    assert get_provider() is p1
    with default_provider("mock2"):
        assert get_provider() is p2
    # back to global default
    assert get_provider() is p1


def test_env_bootstrap(monkeypatch):
    clear_registry()
    # Set env to bootstrap default provider
    monkeypatch.setenv("LOGILLM_DEFAULT_PROVIDER", "mock")
    monkeypatch.setenv("LOGILLM_DEFAULT_MODEL", "m3")
    # get_provider should auto-bootstrap
    p = get_provider()
    assert p.name == "mock"


def test_set_default_provider_name():
    clear_registry()
    pa = create_and_register_provider("mock", name="a", model="ma")
    pb = create_and_register_provider("mock", name="b", model="mb")
    set_default_provider("b")
    assert get_provider() is pb
