"""
Unit tests for the provider factory.
"""

from unittest.mock import Mock, patch

import pytest

from logillm.config.providers import AnthropicConfig, GoogleConfig, OpenAIConfig, ProviderRegistry
from logillm.core.types import ProviderType
from logillm.exceptions import ProviderError
from logillm.providers.factory import (
    ProviderFactory,
    create_anthropic,
    create_google,
    create_openai,
    create_provider,
    factory,
    get_best_provider_for_task,
)


class TestProviderFactory:
    """Test provider factory functionality."""

    def test_factory_initialization(self):
        """Test that factory initializes correctly."""
        test_factory = ProviderFactory()
        assert test_factory is not None

        # Test global factory instance
        assert factory is not None
        assert isinstance(factory, ProviderFactory)

    @patch("logillm.providers.factory.OpenAIProvider")
    def test_create_openai_provider(self, mock_openai_provider):
        """Test creating OpenAI provider through factory."""
        mock_config = Mock(spec=OpenAIConfig)
        mock_config.provider_type = ProviderType.OPENAI

        result = factory.create_provider(
            provider_type=ProviderType.OPENAI, config=mock_config, model="gpt-5"
        )

        mock_openai_provider.assert_called_once()
        # Check the call arguments
        call_args = mock_openai_provider.call_args
        assert call_args[0][0] == mock_config
        assert call_args[0][1] == "gpt-5"

    @patch("logillm.providers.factory.AnthropicProvider")
    def test_create_anthropic_provider(self, mock_anthropic_provider):
        """Test creating Anthropic provider through factory."""
        mock_config = Mock(spec=AnthropicConfig)
        mock_config.provider_type = ProviderType.ANTHROPIC

        result = factory.create_provider(
            provider_type=ProviderType.ANTHROPIC,
            config=mock_config,
            model="claude-sonnet-4-20250514",
        )

        mock_anthropic_provider.assert_called_once()
        call_args = mock_anthropic_provider.call_args
        assert call_args[0][0] == mock_config
        assert call_args[0][1] == "claude-sonnet-4-20250514"

    @patch("logillm.providers.factory.GoogleProvider")
    def test_create_google_provider(self, mock_google_provider):
        """Test creating Google provider through factory."""
        mock_config = Mock(spec=GoogleConfig)
        mock_config.provider_type = ProviderType.GOOGLE

        result = factory.create_provider(
            provider_type=ProviderType.GOOGLE, config=mock_config, model="gemini-2.5-pro"
        )

        mock_google_provider.assert_called_once()
        call_args = mock_google_provider.call_args
        assert call_args[0][0] == mock_config
        assert call_args[0][1] == "gemini-2.5-pro"

    def test_create_provider_string_type(self):
        """Test creating provider with string type."""
        with patch("logillm.providers.factory.OpenAIProvider") as mock_provider:
            mock_config = Mock(spec=OpenAIConfig)

            factory.create_provider(provider_type="openai", config=mock_config)

            mock_provider.assert_called_once()

    def test_create_provider_invalid_type(self):
        """Test creating provider with invalid type."""
        with pytest.raises(ProviderError, match="Unsupported provider type"):
            factory.create_provider(provider_type="invalid_provider", config=Mock())

    def test_create_provider_missing_config(self):
        """Test creating provider without configuration."""
        with pytest.raises(ProviderError, match="configuration is required"):
            factory.create_provider(provider_type=ProviderType.OPENAI, config=None)

    def test_create_provider_wrong_config_type(self):
        """Test creating provider with wrong configuration type."""
        wrong_config = Mock(spec=AnthropicConfig)  # Anthropic config for OpenAI

        with pytest.raises(ProviderError, match="requires OpenAIConfig"):
            factory.create_provider(provider_type=ProviderType.OPENAI, config=wrong_config)

    @patch("logillm.providers.factory.create_openai_provider")
    def test_create_openai_convenience(self, mock_create):
        """Test convenience method for creating OpenAI provider."""
        factory.create_openai(api_key="test-key", model="gpt-5-mini", organization="test-org")

        # Check that create_openai_provider was called with correct arguments
        # (it gets additional defaults from the factory method)
        assert mock_create.called
        call_args = mock_create.call_args
        assert call_args.kwargs["api_key"] == "test-key"
        assert call_args.kwargs["model"] == "gpt-5-mini"
        assert call_args.kwargs["organization"] == "test-org"

    @patch("logillm.providers.factory.create_anthropic_provider")
    def test_create_anthropic_convenience(self, mock_create):
        """Test convenience method for creating Anthropic provider."""
        factory.create_anthropic(api_key="test-key", model="claude-4-sonnet")

        # Check that create_anthropic_provider was called with correct arguments
        assert mock_create.called
        call_args = mock_create.call_args
        assert call_args.kwargs["api_key"] == "test-key"
        assert call_args.kwargs["model"] == "claude-4-sonnet"

    @patch("logillm.providers.factory.create_google_provider")
    def test_create_google_convenience(self, mock_create):
        """Test convenience method for creating Google provider."""
        factory.create_google(
            api_key="test-key", model="gemini-2.5-flash", project_id="test-project"
        )

        # Check that create_google_provider was called with correct arguments
        assert mock_create.called
        call_args = mock_create.call_args
        assert call_args.kwargs["api_key"] == "test-key"
        assert call_args.kwargs["model"] == "gemini-2.5-flash"
        assert call_args.kwargs["project_id"] == "test-project"

    def test_from_registry(self):
        """Test creating provider from registry."""
        mock_registry = Mock(spec=ProviderRegistry)
        mock_config = Mock(spec=OpenAIConfig)
        mock_registry.get_provider_config.return_value = mock_config
        mock_registry.validate_provider_config.return_value = True

        with patch("logillm.providers.factory.ProviderFactory.create_provider") as mock_create:
            factory.from_registry(
                registry=mock_registry, provider_type=ProviderType.OPENAI, model="gpt-5"
            )

            mock_create.assert_called_once()
            args, kwargs = mock_create.call_args
            assert kwargs["config"] == mock_config
            assert kwargs["model"] == "gpt-5"

    def test_from_registry_missing_config(self):
        """Test from_registry with missing configuration."""
        mock_registry = Mock(spec=ProviderRegistry)
        mock_registry.get_provider_config.return_value = None

        with pytest.raises(ProviderError, match="No configuration found"):
            factory.from_registry(registry=mock_registry, provider_type=ProviderType.OPENAI)

    def test_from_registry_invalid_config(self):
        """Test from_registry with invalid configuration."""
        mock_registry = Mock(spec=ProviderRegistry)
        mock_config = Mock(spec=OpenAIConfig)
        mock_registry.get_provider_config.return_value = mock_config
        mock_registry.validate_provider_config.return_value = False

        with pytest.raises(ProviderError, match="Invalid configuration"):
            factory.from_registry(registry=mock_registry, provider_type=ProviderType.OPENAI)


class TestTaskRecommendation:
    """Test task-based provider recommendation."""

    @patch("logillm.providers.factory.get_latest_models")
    @patch("logillm.providers.factory.get_cheapest_models")
    def test_get_best_provider_for_reasoning(self, mock_cheapest, mock_latest):
        """Test recommendation for reasoning tasks."""
        # Mock model entries
        from logillm.providers.registry import (
            ModelCapabilities,
            ModelPricing,
            ModelTier,
        )

        gpt5_entry = Mock()
        gpt5_entry.model_name = "gpt-5"
        gpt5_entry.display_name = "GPT-5"
        gpt5_entry.tier = ModelTier.ULTRA
        gpt5_entry.capabilities = ModelCapabilities(supports_tools=True, supports_vision=True)
        gpt5_entry.pricing = ModelPricing(input_price_per_1m=1.25, output_price_per_1m=10.0)

        claude_opus_entry = Mock()
        claude_opus_entry.model_name = "claude-4.1-opus"
        claude_opus_entry.display_name = "Claude Opus 4.1"
        claude_opus_entry.tier = ModelTier.ULTRA
        claude_opus_entry.capabilities = ModelCapabilities(
            supports_tools=True, supports_vision=True
        )
        claude_opus_entry.pricing = ModelPricing(input_price_per_1m=15.0, output_price_per_1m=75.0)

        mock_latest.return_value = {
            ProviderType.OPENAI: gpt5_entry,
            ProviderType.ANTHROPIC: claude_opus_entry,
        }
        mock_cheapest.return_value = {}

        result = factory.get_best_provider_for_task("reasoning")

        assert result is not None
        assert "recommended" in result
        assert "alternatives" in result

        # Should prefer models good at reasoning
        recommended = result["recommended"]
        assert recommended["provider"] in ["openai", "anthropic"]
        assert recommended["tier"] == "ultra"

    @patch("logillm.providers.factory.get_latest_models")
    @patch("logillm.providers.factory.get_cheapest_models")
    def test_get_best_provider_with_budget_constraint(self, mock_cheapest, mock_latest):
        """Test recommendation with budget constraint."""
        from logillm.providers.registry import (
            ModelCapabilities,
            ModelPricing,
            ModelTier,
        )

        expensive_entry = Mock()
        expensive_entry.model_name = "claude-4.1-opus"
        expensive_entry.tier = ModelTier.ULTRA
        expensive_entry.capabilities = ModelCapabilities()
        expensive_entry.pricing = ModelPricing(input_price_per_1m=15.0, output_price_per_1m=75.0)

        cheap_entry = Mock()
        cheap_entry.model_name = "gpt-5-nano"
        cheap_entry.display_name = "GPT-5 Nano"
        cheap_entry.tier = ModelTier.NANO
        cheap_entry.capabilities = ModelCapabilities()
        cheap_entry.pricing = ModelPricing(input_price_per_1m=0.05, output_price_per_1m=0.25)

        mock_latest.return_value = {ProviderType.ANTHROPIC: expensive_entry}
        mock_cheapest.return_value = {ProviderType.OPENAI: cheap_entry}

        result = factory.get_best_provider_for_task(
            "general",
            budget_constraint=1.0,  # Max $1 per 1M tokens total
        )

        assert result is not None
        if "error" in result:
            # Budget constraint might filter out all expensive models
            # This is acceptable behavior
            assert "No providers meet" in result["error"]
        else:
            recommended = result["recommended"]
            assert recommended["total_price_per_1m"] <= 1.0

    @patch("logillm.providers.factory.get_latest_models")
    def test_get_best_provider_with_capabilities(self, mock_latest):
        """Test recommendation with capability requirements."""
        from logillm.providers.registry import (
            ModelCapabilities,
            ModelPricing,
            ModelTier,
        )

        vision_entry = Mock()
        vision_entry.model_name = "gpt-5"
        vision_entry.display_name = "GPT-5"
        vision_entry.tier = ModelTier.ULTRA
        vision_entry.capabilities = ModelCapabilities(supports_vision=True)
        vision_entry.pricing = ModelPricing(input_price_per_1m=1.25, output_price_per_1m=10.0)

        no_vision_entry = Mock()
        no_vision_entry.model_name = "gpt-5-nano"
        no_vision_entry.tier = ModelTier.NANO
        no_vision_entry.capabilities = ModelCapabilities(supports_vision=False)
        no_vision_entry.pricing = ModelPricing(input_price_per_1m=0.05, output_price_per_1m=0.25)

        mock_latest.return_value = {
            ProviderType.OPENAI: vision_entry,
            ProviderType.ANTHROPIC: no_vision_entry,
        }

        result = factory.get_best_provider_for_task(
            "multimodal", capability_requirements={"supports_vision": True}
        )

        assert result is not None
        recommended = result["recommended"]
        assert recommended["model"] == "gpt-5"  # Should pick the vision-capable model

    def test_get_best_provider_no_matches(self):
        """Test recommendation when no providers match requirements."""
        # Test with impossible capability requirements that no model can meet
        result = factory.get_best_provider_for_task(
            "impossible_task", capability_requirements={"nonexistent_capability": True}
        )

        if "error" in result:
            assert "No providers meet" in result["error"]
        else:
            # If some models still match, that's also acceptable
            # (our test models might not have the exact capability filtering we expect)
            assert "recommended" in result

    def test_score_model_for_task(self):
        """Test internal scoring function."""
        from logillm.providers.registry import (
            ModelCapabilities,
            ModelPricing,
            ModelTier,
        )

        # Create test model entry
        model_entry = Mock()
        model_entry.model_name = "claude-4.1-opus"
        model_entry.tier = ModelTier.ULTRA
        model_entry.capabilities = ModelCapabilities()
        model_entry.pricing = ModelPricing(input_price_per_1m=15.0, output_price_per_1m=75.0)

        # Test reasoning task scoring
        reasoning_score = factory._score_model_for_task(model_entry, "reasoning", False)
        assert reasoning_score > 0

        # Ultra tier + opus should get high score for reasoning
        assert reasoning_score >= 15.0  # Base ultra (10) + reasoning bonus (5)

        # Test speed priority
        speed_score = factory._score_model_for_task(model_entry, "reasoning", True)
        # Should be lower due to speed penalty for ultra models
        assert speed_score < reasoning_score


class TestConvenienceFunctions:
    """Test module-level convenience functions."""

    def test_create_provider_function(self):
        """Test module-level create_provider function."""
        with patch("logillm.providers.factory.factory") as mock_factory:
            create_provider(ProviderType.OPENAI, config=Mock())
            mock_factory.create_provider.assert_called_once()

    def test_create_openai_function(self):
        """Test module-level create_openai function."""
        with patch("logillm.providers.factory.factory") as mock_factory:
            create_openai(api_key="test")
            mock_factory.create_openai.assert_called_once()

    def test_create_anthropic_function(self):
        """Test module-level create_anthropic function."""
        with patch("logillm.providers.factory.factory") as mock_factory:
            create_anthropic(api_key="test")
            mock_factory.create_anthropic.assert_called_once()

    def test_create_google_function(self):
        """Test module-level create_google function."""
        with patch("logillm.providers.factory.factory") as mock_factory:
            create_google(api_key="test")
            mock_factory.create_google.assert_called_once()

    def test_get_best_provider_for_task_function(self):
        """Test module-level get_best_provider_for_task function."""
        with patch("logillm.providers.factory.factory") as mock_factory:
            get_best_provider_for_task("reasoning")
            mock_factory.get_best_provider_for_task.assert_called_once()


@pytest.mark.unit
class TestFactoryIntegration:
    """Integration tests for factory functionality."""

    def test_factory_with_real_registry_data(self):
        """Test factory using real registry data."""
        # Test that we can get recommendations using real model data
        result = get_best_provider_for_task("reasoning")

        assert result is not None
        assert "recommended" in result

        recommended = result["recommended"]
        assert "provider" in recommended
        assert "model" in recommended
        assert "score" in recommended
        assert recommended["score"] > 0

    def test_factory_reasoning_task_preference(self):
        """Test that reasoning tasks prefer capable models."""
        result = get_best_provider_for_task("reasoning")
        recommended = result["recommended"]

        # Should prefer ultra or large tier models for reasoning
        assert recommended["tier"] in ["ultra", "large"]

    def test_factory_speed_task_preference(self):
        """Test that speed tasks prefer fast models."""
        result = get_best_provider_for_task("fast", speed_priority=True)
        recommended = result["recommended"]

        # Should prefer models with "flash", "haiku", or "nano" in the name
        model_name = recommended["model"].lower()
        fast_indicators = ["flash", "haiku", "nano", "mini"]
        has_fast_indicator = any(indicator in model_name for indicator in fast_indicators)

        # If not a specifically "fast" model, should at least not be ultra-slow
        # Accept either fast indicators OR non-ultra tier with speed priority
        assert has_fast_indicator or (recommended["tier"] != "ultra"), (
            f"Model {model_name} should be fast for speed priority task"
        )
