"""Provider registry for managing available providers.

Thread-safe global registry with optional per-call overrides
via a ContextVar and environment-driven defaults.
Environment variables:
  - LOGILLM_DEFAULT_PROVIDER (e.g., "openai", "anthropic", "mock")
  - LOGILLM_DEFAULT_MODEL (e.g., "gpt-4.1")
"""

import os
import threading
from contextvars import ContextVar
from typing import Any

from .base import Provider, ProviderError

# Global registry of providers
_provider_registry: dict[str, Provider] = {}
_default_provider: str | None = None
_lock = threading.RLock()

# Per-call default override (e.g., within a request scope)
_default_provider_ctx: ContextVar[str | None] = ContextVar("logillm_default_provider", default=None)


def register_provider(
    provider: Provider, name: str | None = None, set_default: bool = False
) -> None:
    """Register a provider in the global registry.

    Args:
        provider: Provider instance to register
        name: Optional name override (defaults to provider.name)
        set_default: Whether to set this as the default provider
    """
    provider_name = name or provider.name
    with _lock:
        _provider_registry[provider_name] = provider
        global _default_provider
        if set_default or _default_provider is None:
            _default_provider = provider_name


def get_provider(name: str | None = None) -> Provider:
    """Get a provider from the registry.

    Args:
        name: Provider name (uses default if None)

    Returns:
        Provider instance

    Raises:
        ProviderError: If provider not found
    """
    with _lock:
        # First preference: explicit name
        resolved = name
        # Second: per-context default
        if resolved is None:
            ctx_default = _default_provider_ctx.get()
            resolved = ctx_default or _default_provider

        # If still not set, try environment bootstrap
        if resolved is None:
            _initialize_default_from_env()
            resolved = _default_provider

        if resolved is None:
            raise ProviderError(
                "No default provider set. Register a provider with set_default=True "
                "or specify a provider name (or set LOGILLM_DEFAULT_PROVIDER)."
            )

        if resolved not in _provider_registry:
            raise ProviderError(
                f"Provider '{resolved}' not found. Available providers: {list(_provider_registry.keys())}"
            )

        return _provider_registry[resolved]


def list_providers() -> list[str]:
    """List all registered provider names."""
    with _lock:
        return list(_provider_registry.keys())


def clear_registry() -> None:
    """Clear all registered providers (mainly for testing)."""
    global _default_provider
    with _lock:
        _provider_registry.clear()
        _default_provider = None
        _default_provider_ctx.set(None)


def create_provider(provider_type: str, **kwargs: Any) -> Provider:
    """Factory function to create providers.

    Args:
        provider_type: Type of provider ("openai", "anthropic", "mock", etc.)
        **kwargs: Provider-specific configuration

    Returns:
        Provider instance

    Raises:
        ImportError: If provider package not installed
        ValueError: If provider type unknown
    """
    provider_type = provider_type.lower()

    if provider_type == "mock":
        from .mock import MockProvider

        return MockProvider(**kwargs)

    elif provider_type == "openai":
        try:
            from .openai import OpenAIProvider

            return OpenAIProvider(**kwargs)
        except ImportError as e:
            raise ImportError(
                "OpenAI provider requires the 'openai' package. "
                "Install it with: pip install logillm[openai]"
            ) from e

    elif provider_type == "anthropic":
        try:
            from .anthropic import AnthropicProvider

            return AnthropicProvider(**kwargs)
        except ImportError as e:
            raise ImportError(
                "Anthropic provider requires the 'anthropic' package. "
                "Install it with: pip install logillm[anthropic]"
            ) from e

    elif provider_type == "google" or provider_type == "gemini":
        try:
            from .google import GoogleProvider

            return GoogleProvider(**kwargs)
        except ImportError as e:
            raise ImportError(
                "Google provider requires the 'google-generativeai' package. "
                "Install it with: pip install logillm[google]"
            ) from e

    else:
        raise ValueError(
            f"Unknown provider type: {provider_type}. "
            f"Available types: mock, openai, anthropic, google"
        )


def create_and_register_provider(provider_type: str, *, name: str | None = None, set_default: bool = False, **kwargs: Any) -> Provider:
    """Create a provider and register it in one call.

    Args:
        provider_type: "openai", "anthropic", "google", or "mock"
        name: Optional registry name (defaults to provider.name)
        set_default: Whether to set as default provider
        **kwargs: Provider-specific args
    """
    p = create_provider(provider_type, **kwargs)
    register_provider(p, name=name, set_default=set_default)
    return p


def set_default_provider(name: str | None) -> None:
    """Set the process-wide default provider name (thread-safe)."""
    global _default_provider
    with _lock:
        _default_provider = name


class default_provider:
    """Context manager to set a per-context default provider."""

    def __init__(self, name: str | None):
        self._name = name
        self._token = None

    def __enter__(self):
        self._token = _default_provider_ctx.set(self._name)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._token is not None:
            _default_provider_ctx.reset(self._token)


def _initialize_default_from_env() -> None:
    """Bootstrap a default provider from environment if possible.

    Priority:
    1) LOGILLM_DEFAULT_PROVIDER (+ LOGILLM_DEFAULT_MODEL optional)
    2) OPENAI_API_KEY present -> "openai"
    3) ANTHROPIC_API_KEY present -> "anthropic"
    (We avoid auto-selecting google since that provider is currently a stub.)
    """
    provider_name = os.getenv("LOGILLM_DEFAULT_PROVIDER")
    model = os.getenv("LOGILLM_DEFAULT_MODEL")

    # Choose by explicit default first, otherwise pick by available API key
    if not provider_name:
        if os.getenv("OPENAI_API_KEY"):
            provider_name = "openai"
        elif os.getenv("ANTHROPIC_API_KEY"):
            provider_name = "anthropic"
        else:
            return

    try:
        p = create_provider(provider_name, model=model) if model else create_provider(provider_name)
        register_provider(p, set_default=True)
    except Exception:
        # Silent fail; caller will still see meaningful errors from get_provider
        pass
