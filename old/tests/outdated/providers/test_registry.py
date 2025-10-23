"""Test model registry and metadata system."""

import pytest
from datetime import datetime
from typing import Optional

from logillm.providers.registry import (
    ModelRegistry,
    ModelEntry,
    ModelCapabilities,
    ModelPricing,
    ModelTier,
    ProviderType,
)


class TestModelCapabilities:
    """Test ModelCapabilities dataclass."""

    def test_capabilities_creation(self):
        """Test creating model capabilities."""
        caps = ModelCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_audio=True,
            supports_json_mode=True,
            supports_native_structured=True,
            max_context_tokens=128000,
            max_output_tokens=4096
        )
        assert caps.supports_tools is True
        assert caps.supports_vision is True
        assert caps.max_context_tokens == 128000
        assert caps.max_output_tokens == 4096

    def test_capabilities_defaults(self):
        """Test capabilities with defaults."""
        caps = ModelCapabilities()
        assert caps.supports_tools is False
        assert caps.supports_streaming is True
        assert caps.supports_vision is False
        assert caps.supports_audio is False
        assert caps.supports_json_mode is False
        assert caps.supports_native_structured is False
        assert caps.max_context_tokens is None
        assert caps.max_output_tokens is None

    def test_capabilities_comparison(self):
        """Test comparing capabilities."""
        caps1 = ModelCapabilities(supports_tools=True, max_context_tokens=128000)
        caps2 = ModelCapabilities(supports_tools=True, max_context_tokens=128000)
        caps3 = ModelCapabilities(supports_tools=False, max_context_tokens=64000)

        assert caps1 == caps2
        assert caps1 != caps3


class TestModelPricing:
    """Test ModelPricing dataclass."""

    def test_pricing_creation(self):
        """Test creating model pricing."""
        pricing = ModelPricing(
            input_price_per_1m=0.01,
            output_price_per_1m=0.03,
            cached_input_price_per_1m=0.005,
            batch_input_price_per_1m=0.005,
            batch_output_price_per_1m=0.015
        )
        assert pricing.input_price_per_1m == 0.01
        assert pricing.output_price_per_1m == 0.03
        assert pricing.cached_input_price_per_1m == 0.005
        assert pricing.batch_input_price_per_1m == 0.005
        assert pricing.batch_output_price_per_1m == 0.015

    def test_pricing_defaults(self):
        """Test pricing with defaults."""
        pricing = ModelPricing(
            input_price_per_1m=0.01,
            output_price_per_1m=0.03
        )
        assert pricing.input_price_per_1m == 0.01
        assert pricing.output_price_per_1m == 0.03
        assert pricing.cached_input_price_per_1m is None
        assert pricing.batch_input_price_per_1m is None
        assert pricing.batch_output_price_per_1m is None

    def test_pricing_calculate_cost(self):
        """Test calculating cost based on token usage."""
        pricing = ModelPricing(
            input_price_per_1m=0.01,
            output_price_per_1m=0.03
        )

        # Calculate cost for 1000 input tokens and 500 output tokens
        cost = pricing.calculate_cost(input_tokens=1000, output_tokens=500)
        expected = (1000 * 0.01 / 1_000_000) + (500 * 0.03 / 1_000_000)
        assert cost == pytest.approx(expected)

    def test_pricing_calculate_cached_cost(self):
        """Test calculating cost with cached input."""
        pricing = ModelPricing(
            input_price_per_1m=0.01,
            output_price_per_1m=0.03,
            cached_input_price_per_1m=0.005
        )

        cost = pricing.calculate_cost(
            input_tokens=1000,
            output_tokens=500,
            cached_tokens=800
        )
        # 200 regular input + 800 cached + 500 output
        expected = (200 * 0.01 / 1_000_000) + (800 * 0.005 / 1_000_000) + (500 * 0.03 / 1_000_000)
        assert cost == pytest.approx(expected)


class TestModelEntry:
    """Test ModelEntry dataclass."""

    def test_entry_creation(self):
        """Test creating model entry."""
        caps = ModelCapabilities(supports_tools=True)
        pricing = ModelPricing(input_price_per_1m=0.01, output_price_per_1m=0.03)

        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4o-mini",
            display_name="GPT-4 Omni Mini",
            capabilities=caps,
            pricing=pricing,
            tier=ModelTier.STANDARD,
            deprecated=False
        )

        assert entry.provider == ProviderType.OPENAI
        assert entry.model_name == "gpt-4o-mini"
        assert entry.display_name == "GPT-4 Omni Mini"
        assert entry.capabilities.supports_tools is True
        assert entry.pricing.input_price_per_1m == 0.01
        assert entry.tier == ModelTier.STANDARD
        assert entry.deprecated is False

    def test_entry_model_string(self):
        """Test getting model string."""
        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        )
        assert entry.get_model_string() == "openai:gpt-4"

    def test_entry_is_available(self):
        """Test checking if model is available."""
        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE,
            deprecated=False
        )
        assert entry.is_available() is True

        entry.deprecated = True
        assert entry.is_available() is False

    def test_entry_supports_capability(self):
        """Test checking capability support."""
        caps = ModelCapabilities(
            supports_tools=True,
            supports_vision=False
        )
        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=caps,
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        )

        assert entry.supports_capability("tools") is True
        assert entry.supports_capability("vision") is False
        assert entry.supports_capability("unknown") is False


class TestModelRegistry:
    """Test ModelRegistry functionality."""

    def setup_method(self):
        """Reset registry before each test."""
        ModelRegistry._models.clear()
        ModelRegistry._aliases.clear()

    def test_registry_register(self):
        """Test registering a model."""
        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        )

        ModelRegistry.register(entry)
        assert "openai:gpt-4" in ModelRegistry._models

    def test_registry_get(self):
        """Test getting model from registry."""
        entry = ModelEntry(
            provider=ProviderType.ANTHROPIC,
            model_name="claude-3-haiku",
            display_name="Claude 3 Haiku",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.001, 0.005),
            tier=ModelTier.MINI
        )

        ModelRegistry.register(entry)
        retrieved = ModelRegistry.get("anthropic:claude-3-haiku")
        assert retrieved == entry

    def test_registry_get_nonexistent(self):
        """Test getting nonexistent model."""
        result = ModelRegistry.get("nonexistent:model")
        assert result is None

    def test_registry_list_all(self):
        """Test listing all models."""
        # Register multiple models
        entries = [
            ModelEntry(
                provider=ProviderType.OPENAI,
                model_name="gpt-4",
                display_name="GPT-4",
                capabilities=ModelCapabilities(),
                pricing=ModelPricing(0.01, 0.03),
                tier=ModelTier.LARGE
            ),
            ModelEntry(
                provider=ProviderType.ANTHROPIC,
                model_name="claude-3",
                display_name="Claude 3",
                capabilities=ModelCapabilities(),
                pricing=ModelPricing(0.008, 0.024),
                tier=ModelTier.LARGE
            ),
            ModelEntry(
                provider=ProviderType.GOOGLE,
                model_name="gemini-pro",
                display_name="Gemini Pro",
                capabilities=ModelCapabilities(),
                pricing=ModelPricing(0.001, 0.002),
                tier=ModelTier.STANDARD
            )
        ]

        for entry in entries:
            ModelRegistry.register(entry)

        all_models = ModelRegistry.list_models()
        assert len(all_models) == 3

    def test_registry_list_by_provider(self):
        """Test listing models by provider."""
        # Register models from different providers
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-3.5",
            display_name="GPT-3.5",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.001, 0.002),
            tier=ModelTier.STANDARD
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.ANTHROPIC,
            model_name="claude-3",
            display_name="Claude 3",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.008, 0.024),
            tier=ModelTier.LARGE
        ))

        openai_models = ModelRegistry.list_models(provider=ProviderType.OPENAI)
        assert len(openai_models) == 2
        assert all(m.provider == ProviderType.OPENAI for m in openai_models)

        anthropic_models = ModelRegistry.list_models(provider=ProviderType.ANTHROPIC)
        assert len(anthropic_models) == 1
        assert anthropic_models[0].provider == ProviderType.ANTHROPIC

    def test_registry_list_by_capability(self):
        """Test listing models by capability."""
        # Register models with different capabilities
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4-vision",
            display_name="GPT-4 Vision",
            capabilities=ModelCapabilities(supports_vision=True, supports_tools=True),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(supports_tools=True),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.ANTHROPIC,
            model_name="claude-3-vision",
            display_name="Claude 3 Vision",
            capabilities=ModelCapabilities(supports_vision=True),
            pricing=ModelPricing(0.008, 0.024),
            tier=ModelTier.LARGE
        ))

        vision_models = ModelRegistry.list_models(capability="supports_vision")
        assert len(vision_models) == 2
        assert all(m.capabilities.supports_vision for m in vision_models)

        tools_models = ModelRegistry.list_models(capability="supports_tools")
        assert len(tools_models) == 2
        assert all(m.capabilities.supports_tools for m in tools_models)

    def test_registry_list_by_tier(self):
        """Test listing models by tier."""
        # Register models of different tiers
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-5",
            display_name="GPT-5",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.05, 0.15),
            tier=ModelTier.ULTRA
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4o-mini",
            display_name="GPT-4 Mini",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.0001, 0.0002),
            tier=ModelTier.MINI
        ))

        ultra_models = ModelRegistry.list_models(tier=ModelTier.ULTRA)
        assert len(ultra_models) == 1
        assert ultra_models[0].tier == ModelTier.ULTRA

        large_models = ModelRegistry.list_models(tier=ModelTier.LARGE)
        assert len(large_models) == 1
        assert large_models[0].tier == ModelTier.LARGE

    def test_registry_add_alias(self):
        """Test adding model alias."""
        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4o-mini-2024-07-18",
            display_name="GPT-4 Omni Mini",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.0001, 0.0002),
            tier=ModelTier.MINI
        )
        ModelRegistry.register(entry)

        # Add alias
        ModelRegistry.add_alias("gpt4-mini", "openai:gpt-4o-mini-2024-07-18")

        # Should be able to get by alias
        retrieved = ModelRegistry.get("gpt4-mini")
        assert retrieved == entry

    def test_registry_get_cheapest(self):
        """Test getting cheapest model."""
        # Register models with different pricing
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.ANTHROPIC,
            model_name="claude-3-haiku",
            display_name="Claude 3 Haiku",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.0001, 0.0005),
            tier=ModelTier.MINI
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.GOOGLE,
            model_name="gemini-nano",
            display_name="Gemini Nano",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.00001, 0.00002),
            tier=ModelTier.NANO
        ))

        cheapest = ModelRegistry.get_cheapest()
        assert cheapest.model_name == "gemini-nano"
        assert cheapest.pricing.input_price_per_1m == 0.00001

    def test_registry_get_cheapest_with_capability(self):
        """Test getting cheapest model with specific capability."""
        # Register models with different capabilities and pricing
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4-vision",
            display_name="GPT-4 Vision",
            capabilities=ModelCapabilities(supports_vision=True),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.ANTHROPIC,
            model_name="claude-3-haiku-vision",
            display_name="Claude 3 Haiku Vision",
            capabilities=ModelCapabilities(supports_vision=True),
            pricing=ModelPricing(0.0004, 0.0012),
            tier=ModelTier.MINI
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.GOOGLE,
            model_name="gemini-pro",
            display_name="Gemini Pro",
            capabilities=ModelCapabilities(supports_vision=False),
            pricing=ModelPricing(0.0001, 0.0002),
            tier=ModelTier.STANDARD
        ))

        cheapest_vision = ModelRegistry.get_cheapest(capability="supports_vision")
        assert cheapest_vision.model_name == "claude-3-haiku-vision"
        assert cheapest_vision.capabilities.supports_vision is True

    def test_registry_clear(self):
        """Test clearing registry."""
        # Add some models
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))

        assert len(ModelRegistry._models) > 0
        ModelRegistry.clear()
        assert len(ModelRegistry._models) == 0
        assert len(ModelRegistry._aliases) == 0

    def test_registry_update(self):
        """Test updating model entry."""
        # Register initial model
        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE,
            deprecated=False
        )
        ModelRegistry.register(entry)

        # Update to mark as deprecated
        updated_entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4 (Deprecated)",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE,
            deprecated=True
        )
        ModelRegistry.update(updated_entry)

        retrieved = ModelRegistry.get("openai:gpt-4")
        assert retrieved.deprecated is True
        assert retrieved.display_name == "GPT-4 (Deprecated)"

    def test_registry_remove(self):
        """Test removing model from registry."""
        entry = ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        )
        ModelRegistry.register(entry)
        assert ModelRegistry.get("openai:gpt-4") is not None

        ModelRegistry.remove("openai:gpt-4")
        assert ModelRegistry.get("openai:gpt-4") is None

    def test_registry_to_dict(self):
        """Test exporting registry to dictionary."""
        # Add a few models
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(),
            pricing=ModelPricing(0.01, 0.03),
            tier=ModelTier.LARGE
        ))

        registry_dict = ModelRegistry.to_dict()
        assert "models" in registry_dict
        assert len(registry_dict["models"]) == 1
        assert registry_dict["models"][0]["model_name"] == "gpt-4"