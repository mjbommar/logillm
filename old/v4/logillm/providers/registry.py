"""
LogiLLM v3 Model Registry

Registry of available models with their capabilities, pricing, and metadata.
Includes latest models as of September 2025.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ..core.types import ModelInfo, ProviderType
from ..logging import get_logger

logger = get_logger(__name__)


class ModelTier(Enum):
    """Model performance/capability tiers."""

    NANO = "nano"  # Ultra-lightweight models
    MINI = "mini"  # Small/efficient models
    STANDARD = "standard"  # Regular capability models
    LARGE = "large"  # High-capability models
    ULTRA = "ultra"  # Highest capability models


@dataclass
class ModelCapabilities:
    """Model capability information."""

    supports_tools: bool = False
    supports_streaming: bool = True
    supports_vision: bool = False
    supports_system_message: bool = True
    supports_json_mode: bool = False
    supports_function_calling: bool = False

    # Context and output limits
    max_context_tokens: int | None = None
    max_output_tokens: int | None = None

    # Multimodal capabilities
    supported_image_formats: list[str] = field(default_factory=list)
    supported_audio_formats: list[str] = field(default_factory=list)
    supported_video_formats: list[str] = field(default_factory=list)

    # Explicit modality flags (optional; derived from formats/vision if unset)
    supports_image_input: bool = False
    supports_audio_input: bool = False
    supports_audio_output: bool = False

    # Backward-compatible alias for clarity
    @property
    def supports_native_structured_output(self) -> bool:  # noqa: D401 - simple alias
        """Alias of supports_json_mode for native structured output capability."""
        return bool(self.supports_json_mode)


@dataclass
class ModelPricing:
    """Model pricing information (per 1M tokens).

    Note: Some models (e.g., OpenAI o1) have separate reasoning token pricing.
    We include an optional field to preserve v2 pricing data completeness.
    """

    input_price_per_1m: float
    output_price_per_1m: float
    currency: str = "USD"

    # Optional batch pricing
    batch_input_discount: float | None = None  # Percentage discount
    batch_output_discount: float | None = None

    # Optional reasoning token pricing (per 1M reasoning tokens)
    reasoning_price_per_1m: float | None = None

    def get_input_cost(self, tokens: int, batch: bool = False) -> float:
        """Calculate input cost for given tokens."""
        price = self.input_price_per_1m
        if batch and self.batch_input_discount:
            price *= 1 - self.batch_input_discount / 100
        return (tokens / 1_000_000) * price

    def get_output_cost(self, tokens: int, batch: bool = False) -> float:
        """Calculate output cost for given tokens."""
        price = self.output_price_per_1m
        if batch and self.batch_output_discount:
            price *= 1 - self.batch_output_discount / 100
        return (tokens / 1_000_000) * price

    def get_reasoning_cost(self, tokens: int) -> float:
        """Calculate reasoning token cost if pricing is available.

        Returns 0.0 when reasoning pricing is not defined.
        """
        if not self.reasoning_price_per_1m:
            return 0.0
        return (tokens / 1_000_000) * float(self.reasoning_price_per_1m)

    def get_total_cost(self, input_tokens: int, output_tokens: int, batch: bool = False) -> float:
        """Calculate total cost for input and output tokens.

        Note: Reasoning tokens are not included here since v3 Usage does not
        track them. Providers that surface reasoning tokens should call
        get_reasoning_cost(tokens) and add it to the total if desired.
        """
        return self.get_input_cost(input_tokens, batch) + self.get_output_cost(output_tokens, batch)


@dataclass
class ModelRegistryEntry:
    """Complete model registry entry."""

    # Basic info
    provider: ProviderType
    model_name: str
    display_name: str
    tier: ModelTier

    # Capabilities and pricing
    capabilities: ModelCapabilities
    pricing: ModelPricing

    # Metadata
    release_date: str | None = None
    description: str | None = None
    deprecated: bool = False
    beta: bool = False

    # Provider-specific identifiers
    provider_model_id: str | None = None

    def to_model_info(self) -> ModelInfo:
        """Convert to core ModelInfo type."""
        return ModelInfo(
            provider=self.provider,
            model_name=self.model_name,
            model_family=self.tier.value,
            supports_tools=self.capabilities.supports_tools,
            supports_streaming=self.capabilities.supports_streaming,
            supports_vision=self.capabilities.supports_vision,
            supports_system_message=self.capabilities.supports_system_message,
            max_tokens=self.capabilities.max_output_tokens,
            max_context_length=self.capabilities.max_context_tokens,
            input_price_per_1m=self.pricing.input_price_per_1m,
            output_price_per_1m=self.pricing.output_price_per_1m,
            metadata={
                "tier": self.tier.value,
                "display_name": self.display_name,
                "release_date": self.release_date,
                "description": self.description,
                "deprecated": self.deprecated,
                "beta": self.beta,
                "capabilities": self.capabilities,
                "pricing": self.pricing,
            },
        )


# Model Registry - Latest Models as of September 2025
MODEL_REGISTRY: dict[str, ModelRegistryEntry] = {
    # ========================================================================
    # OpenAI Models
    # ========================================================================
    # GPT-5 Series (September 2025)
    "gpt-5": ModelRegistryEntry(
        provider=ProviderType.OPENAI,
        model_name="gpt-5",
        display_name="GPT-5",
        tier=ModelTier.ULTRA,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=1_000_000,
            max_output_tokens=100_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
            supported_audio_formats=["mp3", "wav", "m4a"],
            supported_video_formats=["mp4", "mov", "avi"],
        ),
        pricing=ModelPricing(
            input_price_per_1m=1.25,
            output_price_per_1m=10.0,
            batch_input_discount=50.0,
            batch_output_discount=50.0,
        ),
        release_date="2025-09",
        description="Most capable OpenAI model with advanced reasoning and multimodal capabilities",
    ),
    "gpt-5-mini": ModelRegistryEntry(
        provider=ProviderType.OPENAI,
        model_name="gpt-5-mini",
        display_name="GPT-5 Mini",
        tier=ModelTier.STANDARD,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=500_000,
            max_output_tokens=50_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
        ),
        pricing=ModelPricing(
            input_price_per_1m=0.25,
            output_price_per_1m=2.0,
            batch_input_discount=50.0,
            batch_output_discount=50.0,
        ),
        release_date="2025-09",
        description="Efficient version of GPT-5 with strong performance at lower cost",
    ),
    "gpt-5-nano": ModelRegistryEntry(
        provider=ProviderType.OPENAI,
        model_name="gpt-5-nano",
        display_name="GPT-5 Nano",
        tier=ModelTier.NANO,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=False,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=100_000,
            max_output_tokens=10_000,
        ),
        pricing=ModelPricing(
            input_price_per_1m=0.05,
            output_price_per_1m=0.25,
            batch_input_discount=50.0,
            batch_output_discount=50.0,
        ),
        release_date="2025-09",
        description="Ultra-efficient model for high-volume use cases",
    ),
    # Legacy OpenAI Models
    "gpt-4o": ModelRegistryEntry(
        provider=ProviderType.OPENAI,
        model_name="gpt-4o",
        display_name="GPT-4o",
        tier=ModelTier.LARGE,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=128_000,
            max_output_tokens=16_384,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
        ),
        pricing=ModelPricing(input_price_per_1m=2.50, output_price_per_1m=10.00),
        release_date="2024-05",
        description="Previous generation flagship model",
    ),
    # ========================================================================
    # Anthropic Models
    # ========================================================================
    # Claude 4.1 Series (September 2025)
    "claude-4.1-opus": ModelRegistryEntry(
        provider=ProviderType.ANTHROPIC,
        model_name="claude-4.1-opus",
        display_name="Claude Opus 4.1",
        tier=ModelTier.ULTRA,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=1_000_000,
            max_output_tokens=100_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
        ),
        pricing=ModelPricing(input_price_per_1m=15.0, output_price_per_1m=75.0),
        release_date="2025-09",
        description="Most powerful Claude model with exceptional reasoning and analysis capabilities",
    ),
    "claude-4-sonnet": ModelRegistryEntry(
        provider=ProviderType.ANTHROPIC,
        model_name="claude-4-sonnet",
        display_name="Claude Sonnet 4",
        tier=ModelTier.LARGE,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=500_000,
            max_output_tokens=50_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
        ),
        pricing=ModelPricing(input_price_per_1m=3.0, output_price_per_1m=15.0),
        release_date="2025-09",
        description="Balanced Claude model with strong performance across all tasks",
    ),
    "claude-3.5-haiku": ModelRegistryEntry(
        provider=ProviderType.ANTHROPIC,
        model_name="claude-3.5-haiku",
        display_name="Claude Haiku 3.5",
        tier=ModelTier.STANDARD,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=200_000,
            max_output_tokens=20_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
        ),
        pricing=ModelPricing(input_price_per_1m=0.80, output_price_per_1m=4.0),
        release_date="2025-09",
        description="Fast, efficient Claude model for high-throughput applications",
    ),
    "claude-4-opus-20250514": ModelRegistryEntry(
        provider=ProviderType.ANTHROPIC,
        model_name="claude-4-opus-20250514",
        display_name="Claude Opus 4 (2025-05-14)",
        tier=ModelTier.ULTRA,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=1_000_000,
            max_output_tokens=100_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
        ),
        pricing=ModelPricing(
            input_price_per_1m=15.0,
            output_price_per_1m=75.0,
        ),
        release_date="2025-05",
        description="Claude 4 Opus refresh with enhanced reasoning and multimodal capabilities",
    ),
    "claude-4-sonnet-20250514": ModelRegistryEntry(
        provider=ProviderType.ANTHROPIC,
        model_name="claude-4-sonnet-20250514",
        display_name="Claude Sonnet 4 (2025-05-14)",
        tier=ModelTier.LARGE,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=500_000,
            max_output_tokens=50_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
        ),
        pricing=ModelPricing(
            input_price_per_1m=3.0,
            output_price_per_1m=15.0,
        ),
        release_date="2025-05",
        description="Balanced Claude Sonnet refresh for general-purpose workloads",
    ),
    "claude-4-haiku-20250514": ModelRegistryEntry(
        provider=ProviderType.ANTHROPIC,
        model_name="claude-4-haiku-20250514",
        display_name="Claude Haiku 4 (2025-05-14)",
        tier=ModelTier.STANDARD,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=200_000,
            max_output_tokens=20_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
        ),
        pricing=ModelPricing(
            input_price_per_1m=0.80,
            output_price_per_1m=4.0,
        ),
        release_date="2025-05",
        description="Efficient Claude Haiku refresh optimized for throughput",
    ),
    # Legacy Claude Models
    "claude-3-5-sonnet-20241022": ModelRegistryEntry(
        provider=ProviderType.ANTHROPIC,
        model_name="claude-3-5-sonnet-20241022",
        display_name="Claude 3.5 Sonnet",
        tier=ModelTier.LARGE,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            max_context_tokens=200_000,
            max_output_tokens=8_192,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
        ),
        pricing=ModelPricing(input_price_per_1m=3.00, output_price_per_1m=15.00),
        release_date="2024-10",
        description="Previous generation Claude 3.5 Sonnet",
    ),
    # ========================================================================
    # Google Models
    # ========================================================================
    # Gemini 2.5 Series (September 2025)
    "gemini-2.5-pro": ModelRegistryEntry(
        provider=ProviderType.GOOGLE,
        model_name="gemini-2.5-pro",
        display_name="Gemini 2.5 Pro",
        tier=ModelTier.ULTRA,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=2_000_000,
            max_output_tokens=100_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
            supported_audio_formats=["mp3", "wav", "m4a"],
            supported_video_formats=["mp4", "mov", "avi", "webm"],
        ),
        pricing=ModelPricing(input_price_per_1m=5.0, output_price_per_1m=20.0),
        release_date="2025-09",
        description="Most advanced Gemini model with exceptional multimodal capabilities",
    ),
    "gemini-2.5-flash": ModelRegistryEntry(
        provider=ProviderType.GOOGLE,
        model_name="gemini-2.5-flash",
        display_name="Gemini 2.5 Flash",
        tier=ModelTier.STANDARD,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=1_000_000,
            max_output_tokens=50_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
        ),
        pricing=ModelPricing(input_price_per_1m=0.50, output_price_per_1m=2.0),
        release_date="2025-09",
        description="Fast, efficient Gemini model optimized for speed",
    ),
    "gemini-2.0-flash": ModelRegistryEntry(
        provider=ProviderType.GOOGLE,
        model_name="gemini-2.0-flash",
        display_name="Gemini 2.0 Flash",
        tier=ModelTier.STANDARD,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=500_000,
            max_output_tokens=25_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"],
        ),
        pricing=ModelPricing(input_price_per_1m=0.30, output_price_per_1m=1.20),
        release_date="2025-06",
        description="Previous generation fast Gemini model",
    ),
    "gemini-2.0-pro": ModelRegistryEntry(
        provider=ProviderType.GOOGLE,
        model_name="gemini-2.0-pro",
        display_name="Gemini 2.0 Pro",
        tier=ModelTier.LARGE,
        capabilities=ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=1_000_000,
            max_output_tokens=75_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
            supported_audio_formats=["mp3", "wav", "m4a"],
            supported_video_formats=["mp4", "mov", "avi"],
        ),
        pricing=ModelPricing(input_price_per_1m=3.50, output_price_per_1m=14.0),
        release_date="2025-06",
        description="Previous generation Gemini Pro with strong multimodal capabilities",
    ),
}


# ---------------------------------------------------------------------------
# v2 Compatibility: Ported model capabilities and pricing (August 2025)
# ---------------------------------------------------------------------------
# This block imports model names and capabilities from old/v2 and merges
# corresponding pricing data into the v3 registry. Pricing in v2 was stored
# per 1K tokens; we convert to per 1M tokens by multiplying by 1000.

# v2 capabilities snapshot (subset of fields)
_V2_MODEL_CAPS: dict[str, dict[str, Any]] = {
    # OpenAI GPT-4.1 family
    "gpt-4.1": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 128_000,
        "context_window": 128_000,
    },
    "gpt-4.1-mini": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 16_384,
        "context_window": 128_000,
    },
    "gpt-4.1-preview": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 128_000,
        "context_window": 128_000,
    },
    # OpenAI GPT-4o family
    "gpt-4o": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 128_000,
        "context_window": 128_000,
    },
    "gpt-4o-mini": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 16_384,
        "context_window": 128_000,
    },
    "gpt-4o-audio-preview": {
        "vision": True,
        "audio": True,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 16_384,
        "context_window": 128_000,
    },
    # OpenAI legacy
    "gpt-4": {
        "vision": False,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 8_192,
    },
    "gpt-4-turbo": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 128_000,
    },
    "gpt-4-vision-preview": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 128_000,
    },
    "gpt-3.5-turbo": {
        "vision": False,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 16_385,
    },
    # OpenAI reasoning
    "o1": {
        "vision": False,
        "audio": False,
        "function_calling": False,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 128_000,
    },
    "o1-mini": {
        "vision": False,
        "audio": False,
        "function_calling": False,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 128_000,
    },
    # Anthropic Claude 4 family (2025-05)
    "claude-4-opus-20250514": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    "claude-4-sonnet-20250514": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    "claude-4-haiku-20250514": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    # Anthropic Claude 3 family (legacy, dated and undated aliases)
    "claude-3-opus-20240229": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    "claude-3-sonnet-20240229": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    "claude-3-haiku-20240307": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    # Undated aliases present in v2 docs/pricing
    "claude-3-opus": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    "claude-3-sonnet": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    "claude-3-haiku": {
        "vision": True,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 4_096,
        "context_window": 200_000,
    },
    # Google Gemini
    "gemini-2.5-flash": {
        "vision": True,
        "audio": True,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 1_048_576,
    },
    "gemini-1.5-pro": {
        "vision": True,
        "audio": True,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 1_048_576,
    },
    "gemini-1.5-flash": {
        "vision": True,
        "audio": True,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 1_048_576,
    },
    # Google legacy naming
    "gemini-pro": {
        "vision": False,
        "audio": False,
        "function_calling": True,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 32_768,
    },
    # Mock provider
    "mock-model": {
        "vision": False,
        "audio": False,
        "function_calling": False,
        "streaming": True,
        "max_tokens": 8_192,
        "context_window": 8_192,
    },
}

# v2 pricing per 1M tokens (converted from per 1K)
_V2_PRICING_PER_1M: dict[tuple[str, str], dict[str, float]] = {
    # OpenAI
    ("openai", "gpt-4"): {"in": 30.0, "out": 60.0},
    ("openai", "gpt-4-turbo"): {"in": 10.0, "out": 30.0},
    ("openai", "gpt-4o"): {"in": 5.0, "out": 15.0},
    ("openai", "gpt-4.1-mini"): {"in": 0.15, "out": 0.60},
    ("openai", "gpt-4.1"): {"in": 1.5, "out": 2.0},
    ("openai", "gpt-4.1-preview"): {"in": 1.5, "out": 2.0},
    ("openai", "gpt-4o-mini"): {"in": 0.15, "out": 0.60},
    ("openai", "gpt-4-vision-preview"): {"in": 10.0, "out": 30.0},
    ("openai", "gpt-3.5-turbo"): {"in": 0.50, "out": 1.50},
    ("openai", "o1"): {"in": 15.0, "out": 60.0, "reason": 60.0},
    ("openai", "o1-mini"): {"in": 3.0, "out": 12.0, "reason": 12.0},
    # Anthropic
    ("anthropic", "claude-3-5-sonnet"): {"in": 3.0, "out": 15.0},
    ("anthropic", "claude-3-opus"): {"in": 15.0, "out": 75.0},
    ("anthropic", "claude-3-sonnet"): {"in": 3.0, "out": 15.0},
    ("anthropic", "claude-3-haiku"): {"in": 0.25, "out": 1.25},
    # Google
    ("google", "gemini-pro"): {"in": 0.25, "out": 0.50},
    ("google", "gemini-1.5-pro"): {"in": 3.5, "out": 10.5},
    ("google", "gemini-1.5-flash"): {"in": 0.075, "out": 0.30},
    # Mock
    ("mock", "mock-model"): {"in": 0.01, "out": 0.01},
}


def _infer_provider_for_model(name: str) -> ProviderType:
    nl = name.lower()
    if nl.startswith("gpt-") or nl.startswith("o1"):
        return ProviderType.OPENAI
    if nl.startswith("claude"):
        return ProviderType.ANTHROPIC
    if nl.startswith("gemini"):
        return ProviderType.GOOGLE
    if nl.startswith("mock"):
        return ProviderType.MOCK
    return ProviderType.CUSTOM


def _to_v3_capabilities(v2: dict[str, Any]) -> ModelCapabilities:
    return ModelCapabilities(
        supports_tools=bool(v2.get("function_calling", False)),
        supports_streaming=bool(v2.get("streaming", True)),
        supports_vision=bool(v2.get("vision", False)),
        supports_system_message=True,
        # Heuristic: OpenAI/Google typically support native JSON mode; Anthropic often not.
        supports_json_mode=False,
        supports_function_calling=bool(v2.get("function_calling", False)),
        max_context_tokens=v2.get("context_window"),
        max_output_tokens=v2.get("max_tokens"),
        supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"]
        if v2.get("vision", False)
        else [],
    )


# Merge v2 models into the static registry when missing
for _model_name, _caps in _V2_MODEL_CAPS.items():
    if _model_name in MODEL_REGISTRY:
        continue

    _provider = _infer_provider_for_model(_model_name)

    # Build pricing from v2 map when available
    _pricing_key = (_provider.value, _model_name)
    _p = _V2_PRICING_PER_1M.get(_pricing_key)
    if _p is None:
        # Skip models without pricing to keep registry pricing consistent
        continue
    _pricing = ModelPricing(
        input_price_per_1m=_p.get("in", 0.0),
        output_price_per_1m=_p.get("out", 0.0),
        reasoning_price_per_1m=_p.get("reason"),
    )

    # Capabilities mapping
    _capabilities = _to_v3_capabilities(_caps)

    # Reasonable defaults: set native structured output for OpenAI/Google
    if _provider in (ProviderType.OPENAI, ProviderType.GOOGLE):
        _capabilities.supports_json_mode = True

    MODEL_REGISTRY[_model_name] = ModelRegistryEntry(
        provider=_provider,
        model_name=_model_name,
        display_name=_model_name,
        tier=ModelTier.STANDARD,
        capabilities=_capabilities,
        pricing=_pricing,
        description="Ported from v2 capabilities/pricing",
    )

# Note: pricing overrides for v2 overlap are applied after helper definitions


def _apply_env_pricing_overrides() -> int:
    """Apply pricing overrides from environment JSON.

    Expects LOGILLM_MODEL_PRICING to be a JSON object mapping model_name to
    {"input_price_per_1m": float, "output_price_per_1m": float, "reasoning_price_per_1m"?: float}.
    Returns the number of overrides applied.
    """
    env_json = os.getenv("LOGILLM_MODEL_PRICING")
    if not env_json:
        return 0
    try:
        data = json.loads(env_json)
        count = 0
        if isinstance(data, dict):
            for model_name, p in data.items():
                if not isinstance(p, dict):
                    continue
                try:
                    apply_pricing_override(model_name, p)
                    count += 1
                except Exception as e:
                    logger.warning(
                        "Failed to apply pricing override", model=model_name, error=str(e)
                    )
        if count:
            logger.info("Applied pricing overrides from environment", count=count)
        return count
    except Exception as e:
        logger.warning("Invalid LOGILLM_MODEL_PRICING JSON; ignoring", error=str(e))
        return 0


def apply_pricing_override(model_name: str, pricing: dict[str, Any]) -> None:
    """Apply a pricing override for a given model in the global registry."""
    entry = MODEL_REGISTRY.get(model_name)
    if not entry:
        # If model does not exist, create a minimal entry with CUSTOM provider
        MODEL_REGISTRY[model_name] = ModelRegistryEntry(
            provider=ProviderType.CUSTOM,
            model_name=model_name,
            display_name=model_name,
            tier=ModelTier.STANDARD,
            capabilities=infer_capabilities_for(model_name),
            pricing=ModelPricing(0.0, 0.0),
            description="Created via pricing override",
        )
        entry = MODEL_REGISTRY[model_name]

    ip = pricing.get("input_price_per_1m", entry.pricing.input_price_per_1m)
    op = pricing.get("output_price_per_1m", entry.pricing.output_price_per_1m)
    rp = pricing.get("reasoning_price_per_1m", entry.pricing.reasoning_price_per_1m)
    currency = pricing.get("currency", entry.pricing.currency)

    entry.pricing = ModelPricing(
        input_price_per_1m=float(ip),
        output_price_per_1m=float(op),
        currency=currency,
        reasoning_price_per_1m=float(rp) if rp is not None else None,
        batch_input_discount=entry.pricing.batch_input_discount,
        batch_output_discount=entry.pricing.batch_output_discount,
    )


def validate_registry_pricing() -> list[str]:
    """Return a list of model names that have zero/unknown pricing."""
    missing = []
    for name, entry in MODEL_REGISTRY.items():
        if entry.pricing.input_price_per_1m == 0 and entry.pricing.output_price_per_1m == 0:
            missing.append(name)
    return missing


# Apply env overrides, then warn once for unknown pricing entries
__POST_INIT_HOOKS_APPLIED = False


class ModelRegistry:
    """Model registry with search and filtering capabilities."""

    def __init__(self) -> None:
        """Initialize the model registry."""
        self._models = MODEL_REGISTRY.copy()

    def get_model(self, model_name: str) -> ModelRegistryEntry | None:
        """Get model by name."""
        return self._models.get(model_name)

    def get_models_by_provider(self, provider: ProviderType) -> list[ModelRegistryEntry]:
        """Get all models for a provider."""
        return [model for model in self._models.values() if model.provider == provider]

    def get_models_by_tier(self, tier: ModelTier) -> list[ModelRegistryEntry]:
        """Get all models in a tier."""
        return [model for model in self._models.values() if model.tier == tier]

    def get_models_with_capability(self, capability: str) -> list[ModelRegistryEntry]:
        """Get models with specific capability."""
        matching_models = []
        for model in self._models.values():
            if hasattr(model.capabilities, capability) and getattr(model.capabilities, capability):
                matching_models.append(model)
        return matching_models

    def get_models_in_price_range(
        self,
        min_input_price: float | None = None,
        max_input_price: float | None = None,
        min_output_price: float | None = None,
        max_output_price: float | None = None,
    ) -> list[ModelRegistryEntry]:
        """Get models within price range."""
        matching_models = []
        for model in self._models.values():
            pricing = model.pricing

            if min_input_price is not None and pricing.input_price_per_1m < min_input_price:
                continue
            if max_input_price is not None and pricing.input_price_per_1m > max_input_price:
                continue
            if min_output_price is not None and pricing.output_price_per_1m < min_output_price:
                continue
            if max_output_price is not None and pricing.output_price_per_1m > max_output_price:
                continue

            matching_models.append(model)

        return matching_models

    def get_cheapest_models_by_provider(self) -> dict[ProviderType, ModelRegistryEntry]:
        """Get the cheapest model for each provider."""
        cheapest = {}

        for provider in ProviderType:
            if provider == ProviderType.CUSTOM:
                continue

            provider_models = self.get_models_by_provider(provider)
            if provider_models:
                cheapest_model = min(
                    provider_models,
                    key=lambda m: m.pricing.input_price_per_1m + m.pricing.output_price_per_1m,
                )
                cheapest[provider] = cheapest_model

        return cheapest

    def get_most_capable_models_by_provider(self) -> dict[ProviderType, ModelRegistryEntry]:
        """Get the most capable model for each provider."""
        most_capable = {}

        tier_order = [
            ModelTier.ULTRA,
            ModelTier.LARGE,
            ModelTier.STANDARD,
            ModelTier.MINI,
            ModelTier.NANO,
        ]

        for provider in ProviderType:
            if provider == ProviderType.CUSTOM:
                continue

            provider_models = self.get_models_by_provider(provider)
            if provider_models:
                # Sort by tier first, then by context length
                best_model = max(
                    provider_models,
                    key=lambda m: (
                        tier_order.index(m.tier) * -1,  # Negative to reverse order
                        m.capabilities.max_context_tokens or 0,
                    ),
                )
                most_capable[provider] = best_model

        return most_capable

    def search_models(
        self,
        query: str,
        provider: ProviderType | None = None,
        tier: ModelTier | None = None,
        capabilities: set[str] | None = None,
    ) -> list[ModelRegistryEntry]:
        """Search models by query and filters."""
        query_lower = query.lower()
        results = []

        for model in self._models.values():
            # Apply filters
            if provider and model.provider != provider:
                continue
            if tier and model.tier != tier:
                continue

            # Check capabilities
            if capabilities:
                model_capabilities = model.capabilities
                if not all(getattr(model_capabilities, cap, False) for cap in capabilities):
                    continue

            # Check text match
            searchable_text = " ".join(
                [model.model_name, model.display_name, model.description or "", model.tier.value]
            ).lower()

            if query_lower in searchable_text:
                results.append(model)

        return results

    def list_all_models(self, include_deprecated: bool = False) -> list[ModelRegistryEntry]:
        """List all models in the registry."""
        models = list(self._models.values())
        if not include_deprecated:
            models = [m for m in models if not m.deprecated]
        return models

    def add_model(self, model: ModelRegistryEntry) -> None:
        """Add a model to the registry."""
        self._models[model.model_name] = model

    def remove_model(self, model_name: str) -> bool:
        """Remove a model from the registry."""
        if model_name in self._models:
            del self._models[model_name]
            return True
        return False


# Global registry instance
registry = ModelRegistry()


# Convenience functions
def get_model(model_name: str) -> ModelRegistryEntry | None:
    """Get model by name."""
    return registry.get_model(model_name)


# Capability overrides (runtime-configurable)
_capability_overrides: dict[str, dict[str, Any]] = {}


def apply_capability_override(model_name: str, override: dict[str, Any]) -> None:
    """Apply a capability override for a specific model name.

    Args:
        model_name: The model identifier (e.g., 'gpt-5', 'gemini-2.5-flash')
        override: Partial capability fields to override
    """
    if not model_name:
        return
    existing = _capability_overrides.get(model_name, {})
    existing.update(override or {})
    _capability_overrides[model_name] = existing


def load_capability_overrides_from_json(path: str | Path) -> int:
    """Load capability overrides from a JSON file.

    The JSON must map model_name -> partial capability dictionary.
    Returns number of overrides applied.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Overrides file not found: {p}")
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        raise ValueError("Overrides JSON must contain an object mapping model names to overrides")
    count = 0
    for model, override in data.items():
        if isinstance(override, dict):
            apply_capability_override(model, override)
            count += 1
    return count


def infer_capabilities_for(model_name: str) -> ModelCapabilities:
    """Infer capabilities for an unknown model using provider/name heuristics.

    This uses conservative defaults derived from provider families and
    pydantic-ai provider prefixes/naming conventions. When in doubt, prefer
    disabling capabilities rather than over-claiming.
    """
    name = (model_name or "").lower()

    # OpenAI family: "gpt-*", "o*" variants
    if name.startswith("gpt-") or name.startswith("o") or "gpt" in name:
        caps = ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=("4o" in name or "omni" in name or "gpt-5" in name),
            supports_system_message=True,
            supports_json_mode=True,  # native JSON mode
            supports_function_calling=True,
            max_context_tokens=128_000,
            max_output_tokens=16_384,
        )
        # Heuristic: audio input/output more common on omni/4o audio models
        if "omni" in name or "4o" in name or "audio" in name:
            caps.supports_audio_input = True
            caps.supports_audio_output = True
        if caps.supports_vision:
            caps.supported_image_formats = ["png", "jpg", "jpeg", "gif", "webp"]
        return caps

    # Anthropic family: "claude-*"
    if name.startswith("claude") or "claude" in name:
        # Default: function calling supported; native JSON less consistent
        vision = any(t in name for t in ["opus", "sonnet", "haiku", "vision", "4."])
        return ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=vision,
            supports_system_message=True,
            supports_json_mode=False,
            supports_function_calling=True,
            max_context_tokens=200_000,
            max_output_tokens=8_192,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp"] if vision else [],
        )

    # Google family: "gemini-*" (AI Studio) or Vertex
    if name.startswith("gemini") or "google" in name:
        caps = ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_system_message=True,
            supports_json_mode=True,
            supports_function_calling=True,
            max_context_tokens=1_000_000,
            max_output_tokens=50_000,
            supported_image_formats=["png", "jpg", "jpeg", "gif", "webp", "pdf"],
            supported_audio_formats=["mp3", "wav", "m4a"],
        )
        caps.supports_audio_input = True
        return caps

    # Default conservative baseline: text-only, tool calling unknown
    return ModelCapabilities(
        supports_tools=False,
        supports_streaming=True,
        supports_vision=False,
        supports_system_message=True,
        supports_json_mode=False,
        supports_function_calling=False,
        max_context_tokens=128_000,
        max_output_tokens=8_192,
    )


def get_model_capabilities(model_name: str) -> ModelCapabilities:
    """Get capabilities for a model from registry or inferred heuristics."""
    entry = get_model(model_name)
    caps = entry.capabilities if entry else infer_capabilities_for(model_name)
    # Apply overrides if present
    if model_name in _capability_overrides:
        for key, value in _capability_overrides[model_name].items():
            if hasattr(caps, key):
                setattr(caps, key, value)
    return caps


def supports_function_calling(model_name: str) -> bool:
    """Check if a model supports function/tool calling."""
    return bool(get_model_capabilities(model_name).supports_function_calling)


def supports_native_structured_output(model_name: str) -> bool:
    """Check if a model supports native structured output (JSON mode)."""
    caps = get_model_capabilities(model_name)
    return bool(caps.supports_json_mode)


def get_modalities(model_name: str) -> dict[str, bool]:
    """Return modality support booleans for a model."""
    caps = get_model_capabilities(model_name)
    # Derive input capabilities from formats if explicit flags are not set
    image_in = (
        caps.supports_image_input or caps.supports_vision or bool(caps.supported_image_formats)
    )
    audio_in = caps.supports_audio_input or bool(caps.supported_audio_formats)
    audio_out = caps.supports_audio_output or False
    video_in = bool(caps.supported_video_formats)
    return {
        "image_input": bool(image_in),
        "audio_input": bool(audio_in),
        "audio_output": bool(audio_out),
        "video_input": bool(video_in),
    }


def get_limits(model_name: str) -> dict[str, int | None]:
    """Return token limits for a model (context and output)."""
    caps = get_model_capabilities(model_name)
    return {
        "max_context_tokens": caps.max_context_tokens,
        "max_output_tokens": caps.max_output_tokens,
    }


def get_models_by_provider(provider: ProviderType) -> list[ModelRegistryEntry]:
    """Get all models for a provider."""
    return registry.get_models_by_provider(provider)


def get_latest_models() -> dict[ProviderType, ModelRegistryEntry]:
    """Get the latest/most capable model for each provider."""
    return registry.get_most_capable_models_by_provider()


def get_cheapest_models() -> dict[ProviderType, ModelRegistryEntry]:
    """Get the cheapest model for each provider."""
    return registry.get_cheapest_models_by_provider()


# Post-init registry adjustments (apply env pricing overrides and v2 pricing)
def _apply_post_init_hooks_once() -> None:
    global __POST_INIT_HOOKS_APPLIED
    if __POST_INIT_HOOKS_APPLIED:
        return
    _apply_env_pricing_overrides()
    # Override pricing for overlapping v2 models and create entries for pricing-only models
    for (_prov, _model), _p in _V2_PRICING_PER_1M.items():
        entry = MODEL_REGISTRY.get(_model)
        if entry is None:
            prov = (
                ProviderType(_prov)
                if _prov in ProviderType._value2member_map_
                else ProviderType.CUSTOM
            )
            caps = (
                _to_v3_capabilities(_V2_MODEL_CAPS.get(_model, {}))
                if _model in _V2_MODEL_CAPS
                else infer_capabilities_for(_model)
            )
            if prov in (ProviderType.OPENAI, ProviderType.GOOGLE):
                caps.supports_json_mode = True
            MODEL_REGISTRY[_model] = ModelRegistryEntry(
                provider=prov,
                model_name=_model,
                display_name=_model,
                tier=ModelTier.STANDARD,
                capabilities=caps,
                pricing=ModelPricing(0.0, 0.0),
                description="Created from v2 pricing",
            )
            entry = MODEL_REGISTRY[_model]

        if entry.provider.value == _prov or entry.provider == ProviderType.CUSTOM:
            entry.pricing = ModelPricing(
                input_price_per_1m=_p.get("in", entry.pricing.input_price_per_1m),
                output_price_per_1m=_p.get("out", entry.pricing.output_price_per_1m),
                reasoning_price_per_1m=_p.get("reason"),
                currency=entry.pricing.currency,
                batch_input_discount=entry.pricing.batch_input_discount,
                batch_output_discount=entry.pricing.batch_output_discount,
            )

    __POST_INIT_HOOKS_APPLIED = True

    # Ensure all v2 capability models are present in the registry, even if pricing was not specified.
    # This satisfies compatibility tests that expect v2 model names to exist after port.
    for _model, _caps in _V2_MODEL_CAPS.items():
        if _model not in MODEL_REGISTRY:
            prov = _infer_provider_for_model(_model)
            caps = _to_v3_capabilities(_caps)
            # Heuristic: OpenAI/Google usually support native JSON mode
            if prov in (ProviderType.OPENAI, ProviderType.GOOGLE):
                caps.supports_json_mode = True
            MODEL_REGISTRY[_model] = ModelRegistryEntry(
                provider=prov,
                model_name=_model,
                display_name=_model,
                tier=ModelTier.STANDARD,
                capabilities=caps,
                pricing=ModelPricing(0.0, 0.0),
                description="Created from v2 capabilities",
            )


# Apply once at import
_apply_post_init_hooks_once()

__all__ = [
    "ModelTier",
    "ModelCapabilities",
    "ModelPricing",
    "ModelRegistryEntry",
    "ModelRegistry",
    "MODEL_REGISTRY",
    "registry",
    "get_model",
    "apply_capability_override",
    "load_capability_overrides_from_json",
    "apply_pricing_override",
    "validate_registry_pricing",
    "infer_capabilities_for",
    "get_model_capabilities",
    "supports_function_calling",
    "supports_native_structured_output",
    "get_modalities",
    "get_limits",
    "get_models_by_provider",
    "get_latest_models",
    "get_cheapest_models",
]
