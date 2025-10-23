"""
Default Provider Registry (runtime)

Small, thread-safe holder for a process-wide default provider configuration,
aligned with GAP_PLAN_01 M1. This is distinct from the model registry; it
provides ergonomic defaults for quickstarts and examples, with per-call
overrides on Predict and friends.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from ..core.types import AdapterFormat
from . import (
    create_anthropic_provider,
    create_google_provider,
    create_openai_provider,
)
from .base import BaseProvider


@dataclass
class DefaultProviderConfig:
    provider: BaseProvider
    adapter_format: AdapterFormat | None = None
    generation_params: dict[str, Any] = field(default_factory=dict)


_lock = threading.RLock()
_default: DefaultProviderConfig | None = None


def _create_provider_from_name(name: str, model: str | None = None) -> BaseProvider:
    """Create a provider instance by name using environment credentials.

    Priority and env keys are consistent with quickstarts.
    """
    n = name.lower().strip()
    if n == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set for default provider")
        return create_openai_provider(api_key=api_key, model=model or "gpt-4o-mini")
    if n == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set for default provider")
        return create_anthropic_provider(api_key=api_key, model=model or "claude-4-sonnet")
    if n == "google":
        # google create helper can read GEMINI_API_KEY/GOOGLE_API_KEY internally
        return create_google_provider(
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            model=model or "gemini-2.5-flash",
        )
    raise ValueError(f"Unknown provider name: {name}")


def set_default(
    provider: BaseProvider | str,
    model: str | None = None,
    *,
    adapter: AdapterFormat | None = None,
    generation_params: dict[str, Any] | None = None,
) -> None:
    """Set the process-wide default provider and options.

    - If `provider` is a string ("openai"|"anthropic"|"google"), a provider
      instance is created using environment credentials and the optional model.
    - If `provider` is an instance, it is used directly; if `model` is given,
      the instance's model is updated.
    """
    global _default
    with _lock:
        if isinstance(provider, str):
            prov = _create_provider_from_name(provider, model=model)
        else:
            prov = provider
            if model:
                try:
                    prov.model = model
                except Exception:
                    # Best-effort assignment; provider may validate later
                    pass
        _default = DefaultProviderConfig(
            provider=prov,
            adapter_format=adapter,
            generation_params=(generation_params or {}).copy(),
        )


def get_default() -> DefaultProviderConfig | None:
    """Get the current default provider configuration, if any."""
    with _lock:
        return _default


def clear_default() -> None:
    """Clear the current default provider configuration."""
    global _default
    with _lock:
        _default = None


@contextmanager
def with_default_provider(
    provider: BaseProvider | str,
    model: str | None = None,
    *,
    adapter: AdapterFormat | None = None,
    generation_params: dict[str, Any] | None = None,
):
    """Context manager to temporarily set a default provider.

    Restores the previous default on exit.
    """
    prev = get_default()
    set_default(provider, model, adapter=adapter, generation_params=generation_params)
    try:
        yield
    finally:
        with _lock:
            # Restore previous default (deep copy generation params to avoid leaks)
            if prev is None:
                clear_default()
            else:
                set_default(
                    prev.provider,
                    prev.provider.model if hasattr(prev.provider, "model") else None,
                    adapter=prev.adapter_format,
                    generation_params=prev.generation_params.copy(),
                )


__all__ = [
    "DefaultProviderConfig",
    "set_default",
    "get_default",
    "clear_default",
    "with_default_provider",
]
