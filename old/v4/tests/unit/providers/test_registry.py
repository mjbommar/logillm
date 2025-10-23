"""
Unit tests for the model registry.
"""


import pytest

from logillm.core.types import ProviderType
from logillm.providers.registry import (
    MODEL_REGISTRY,
    ModelCapabilities,
    ModelPricing,
    ModelRegistry,
    ModelTier,
    get_cheapest_models,
    get_latest_models,
    get_model,
    get_models_by_provider,
    registry,
)


class TestModelRegistry:
    """Test model registry functionality."""

    def test_registry_initialization(self):
        """Test that registry initializes correctly."""
        test_registry = ModelRegistry()
        assert test_registry is not None
        assert len(test_registry._models) > 0

    def test_get_model_exists(self):
        """Test getting an existing model."""
        model = get_model("gpt-5")
        assert model is not None
        assert model.model_name == "gpt-5"
        assert model.provider == ProviderType.OPENAI
        assert model.tier == ModelTier.ULTRA

    def test_get_model_not_exists(self):
        """Test getting a non-existent model."""
        model = get_model("nonexistent-model")
        assert model is None

    def test_get_models_by_provider_openai(self):
        """Test getting OpenAI models."""
        models = get_models_by_provider(ProviderType.OPENAI)
        assert len(models) > 0
        assert all(m.provider == ProviderType.OPENAI for m in models)

        # Check for specific OpenAI models
        model_names = [m.model_name for m in models]
        assert "gpt-5" in model_names
        assert "gpt-5-mini" in model_names
        assert "gpt-5-nano" in model_names

    def test_get_models_by_provider_anthropic(self):
        """Test getting Anthropic models."""
        models = get_models_by_provider(ProviderType.ANTHROPIC)
        assert len(models) > 0
        assert all(m.provider == ProviderType.ANTHROPIC for m in models)

        # Check for specific Anthropic models
        model_names = [m.model_name for m in models]
        assert "claude-4.1-opus" in model_names
        assert "claude-4-sonnet" in model_names
        assert "claude-3.5-haiku" in model_names

    def test_get_models_by_provider_google(self):
        """Test getting Google models."""
        models = get_models_by_provider(ProviderType.GOOGLE)
        assert len(models) > 0
        assert all(m.provider == ProviderType.GOOGLE for m in models)

        # Check for specific Google models
        model_names = [m.model_name for m in models]
        assert "gemini-2.5-pro" in model_names
        assert "gemini-2.5-flash" in model_names

    def test_get_models_by_tier(self):
        """Test getting models by tier."""
        ultra_models = registry.get_models_by_tier(ModelTier.ULTRA)
        assert len(ultra_models) > 0
        assert all(m.tier == ModelTier.ULTRA for m in ultra_models)

        # Ultra models should be the most capable
        ultra_names = [m.model_name for m in ultra_models]
        assert "gpt-5" in ultra_names
        assert "claude-4.1-opus" in ultra_names
        assert "gemini-2.5-pro" in ultra_names

    def test_get_models_with_capability(self):
        """Test getting models with specific capabilities."""
        vision_models = registry.get_models_with_capability("supports_vision")
        assert len(vision_models) > 0
        assert all(m.capabilities.supports_vision for m in vision_models)

        tool_models = registry.get_models_with_capability("supports_tools")
        assert len(tool_models) > 0
        assert all(m.capabilities.supports_tools for m in tool_models)

    def test_get_models_in_price_range(self):
        """Test getting models within price range."""
        # Get cheap models (under $1 input)
        cheap_models = registry.get_models_in_price_range(max_input_price=1.0)
        assert len(cheap_models) > 0
        assert all(m.pricing.input_price_per_1m <= 1.0 for m in cheap_models)

        # Get expensive models (over $10 input)
        expensive_models = registry.get_models_in_price_range(min_input_price=10.0)
        assert len(expensive_models) > 0
        assert all(m.pricing.input_price_per_1m >= 10.0 for m in expensive_models)

    def test_get_latest_models(self):
        """Test getting latest/most capable models."""
        latest = get_latest_models()
        assert len(latest) >= 3  # At least OpenAI, Anthropic, Google

        # Check that we get high-tier models
        assert ProviderType.OPENAI in latest
        assert ProviderType.ANTHROPIC in latest
        assert ProviderType.GOOGLE in latest

        # Should be latest models
        assert latest[ProviderType.OPENAI].model_name == "gpt-5"
        assert latest[ProviderType.ANTHROPIC].model_name == "claude-4.1-opus"
        assert latest[ProviderType.GOOGLE].model_name == "gemini-2.5-pro"

    def test_get_cheapest_models(self):
        """Test getting cheapest models."""
        cheapest = get_cheapest_models()
        assert len(cheapest) >= 3

        # Should include nano/mini/flash variants
        openai_cheapest = cheapest.get(ProviderType.OPENAI)
        assert openai_cheapest is not None
        assert "nano" in openai_cheapest.model_name.lower()

        anthropic_cheapest = cheapest.get(ProviderType.ANTHROPIC)
        assert anthropic_cheapest is not None
        assert "haiku" in anthropic_cheapest.model_name.lower()

        google_cheapest = cheapest.get(ProviderType.GOOGLE)
        assert google_cheapest is not None
        assert "flash" in google_cheapest.model_name.lower()

    def test_search_models(self):
        """Test model search functionality."""
        # Search by model name
        gpt_models = registry.search_models("gpt")
        assert len(gpt_models) > 0
        assert all("gpt" in m.model_name.lower() for m in gpt_models)

        # Search by capability (search for models that have vision AND contain text)
        vision_models = registry.search_models("", capabilities={"supports_vision"})
        assert len(vision_models) > 0
        assert all(m.capabilities.supports_vision for m in vision_models)

        # Search with provider filter
        openai_gpt = registry.search_models("gpt", provider=ProviderType.OPENAI)
        assert len(openai_gpt) > 0
        assert all(m.provider == ProviderType.OPENAI for m in openai_gpt)
        assert all("gpt" in m.model_name.lower() for m in openai_gpt)


class TestModelPricing:
    """Test model pricing calculations."""

    def test_pricing_calculation(self):
        """Test basic pricing calculations."""
        pricing = ModelPricing(input_price_per_1m=1.0, output_price_per_1m=3.0)

        # Test input cost
        input_cost = pricing.get_input_cost(1_000_000)  # 1M tokens
        assert input_cost == 1.0

        input_cost_half = pricing.get_input_cost(500_000)  # 0.5M tokens
        assert input_cost_half == 0.5

        # Test output cost
        output_cost = pricing.get_output_cost(1_000_000)  # 1M tokens
        assert output_cost == 3.0

        output_cost_quarter = pricing.get_output_cost(250_000)  # 0.25M tokens
        assert output_cost_quarter == 0.75

        # Test total cost
        total_cost = pricing.get_total_cost(1_000_000, 1_000_000)
        assert total_cost == 4.0  # 1.0 + 3.0

    def test_batch_pricing(self):
        """Test batch pricing discounts."""
        pricing = ModelPricing(
            input_price_per_1m=2.0,
            output_price_per_1m=6.0,
            batch_input_discount=50.0,  # 50% discount
            batch_output_discount=50.0,
        )

        # Regular pricing
        regular_input = pricing.get_input_cost(1_000_000)
        regular_output = pricing.get_output_cost(1_000_000)
        assert regular_input == 2.0
        assert regular_output == 6.0

        # Batch pricing (50% discount)
        batch_input = pricing.get_input_cost(1_000_000, batch=True)
        batch_output = pricing.get_output_cost(1_000_000, batch=True)
        assert batch_input == 1.0  # 50% of 2.0
        assert batch_output == 3.0  # 50% of 6.0

        # Total with batch discount
        batch_total = pricing.get_total_cost(1_000_000, 1_000_000, batch=True)
        assert batch_total == 4.0  # 1.0 + 3.0


class TestModelCapabilities:
    """Test model capabilities structure."""

    def test_default_capabilities(self):
        """Test default capability values."""
        caps = ModelCapabilities()
        assert caps.supports_tools is False
        assert caps.supports_streaming is True
        assert caps.supports_vision is False
        assert caps.supports_system_message is True
        assert caps.supported_image_formats == []

    def test_advanced_capabilities(self):
        """Test advanced capability configuration."""
        caps = ModelCapabilities(
            supports_vision=True,
            supports_tools=True,
            supported_image_formats=["png", "jpg", "pdf"],
            max_context_tokens=1_000_000,
            max_output_tokens=100_000,
        )

        assert caps.supports_vision is True
        assert caps.supports_tools is True
        assert "png" in caps.supported_image_formats
        assert "pdf" in caps.supported_image_formats
        assert caps.max_context_tokens == 1_000_000
        assert caps.max_output_tokens == 100_000


class TestModelRegistryEntry:
    """Test model registry entry conversion."""

    def test_to_model_info_conversion(self):
        """Test conversion to core ModelInfo type."""
        entry = MODEL_REGISTRY["gpt-5"]
        model_info = entry.to_model_info()

        assert model_info.provider == ProviderType.OPENAI
        assert model_info.model_name == "gpt-5"
        assert model_info.supports_tools is True
        assert model_info.supports_vision is True
        assert model_info.input_price_per_1m == 1.25
        assert model_info.output_price_per_1m == 10.0

        # Check metadata
        assert "tier" in model_info.metadata
        assert "display_name" in model_info.metadata
        assert model_info.metadata["tier"] == ModelTier.ULTRA.value
        assert model_info.metadata["display_name"] == "GPT-5"


@pytest.mark.unit
class TestRegistryIntegration:
    """Integration tests for registry functionality."""

    def test_registry_completeness(self):
        """Test that registry has all expected models."""
        all_models = registry.list_all_models()
        assert len(all_models) >= 12  # Should have at least 12 models

        # Check provider distribution
        providers = set(m.provider for m in all_models)
        expected_providers = {ProviderType.OPENAI, ProviderType.ANTHROPIC, ProviderType.GOOGLE}
        assert providers >= expected_providers

        # Check tier distribution
        tiers = set(m.tier for m in all_models)
        expected_tiers = {ModelTier.ULTRA, ModelTier.LARGE, ModelTier.STANDARD}
        assert tiers >= expected_tiers

    def test_pricing_consistency(self):
        """Test that pricing is consistent across models."""
        all_models = registry.list_all_models()

        for model in all_models:
            # All models should have positive pricing
            assert model.pricing.input_price_per_1m > 0
            assert model.pricing.output_price_per_1m > 0

            # Output should generally be more expensive than input
            assert model.pricing.output_price_per_1m >= model.pricing.input_price_per_1m

            # Ultra tier should generally be more expensive
            if model.tier == ModelTier.ULTRA:
                assert model.pricing.input_price_per_1m >= 1.0  # At least $1/1M

    def test_capability_consistency(self):
        """Test that capabilities are consistent."""
        all_models = registry.list_all_models()

        for model in all_models:
            caps = model.capabilities

            # All recent models should support streaming
            assert caps.supports_streaming is True

            # If supports vision, should have image formats
            if caps.supports_vision:
                assert len(caps.supported_image_formats) > 0

            # Ultra tier models should have advanced capabilities
            if model.tier == ModelTier.ULTRA:
                assert caps.supports_tools is True
                assert caps.max_context_tokens is not None
                assert caps.max_context_tokens >= 100_000
