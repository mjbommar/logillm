"""
LogiLLM v3 Provider Package

Provider implementations for integrating with various LLM APIs through pydantic-ai.
Supports the latest models as of September 2025.
"""

from .anthropic import AnthropicProvider, create_anthropic_provider
from .base import BaseProvider
from .factory import (
    ProviderFactory,
    create_anthropic,
    create_google,
    create_openai,
    create_provider,
    factory,
    get_best_provider_for_task,
)
from .google import GoogleProvider, create_google_provider
from .openai import OpenAIProvider, create_openai_provider
from .registry import (
    MODEL_REGISTRY,
    ModelCapabilities,
    ModelPricing,
    ModelRegistry,
    ModelRegistryEntry,
    ModelTier,
    get_cheapest_models,
    get_latest_models,
    get_model,
    get_models_by_provider,
    registry,
)

# Version info
__version__ = "0.3.0"

__all__ = [
    # Base classes
    "BaseProvider",
    # Provider implementations
    "OpenAIProvider",
    "AnthropicProvider",
    "GoogleProvider",
    # Factory functions
    "ProviderFactory",
    "factory",
    "create_provider",
    "create_openai",
    "create_anthropic",
    "create_google",
    "get_best_provider_for_task",
    # Provider-specific factories
    "create_openai_provider",
    "create_anthropic_provider",
    "create_google_provider",
    # Registry
    "ModelTier",
    "ModelCapabilities",
    "ModelPricing",
    "ModelRegistryEntry",
    "ModelRegistry",
    "MODEL_REGISTRY",
    "registry",
    "get_model",
    "get_models_by_provider",
    "get_latest_models",
    "get_cheapest_models",
]
