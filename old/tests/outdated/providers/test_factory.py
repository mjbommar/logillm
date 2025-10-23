"""Test ProviderFactory for creating provider instances."""

import pytest
import os
from unittest.mock import patch, Mock
from typing import Type

from logillm.providers.factory import (
    ProviderFactory,
    ProviderType,
    get_provider_class,
    auto_detect_provider,
)
from logillm.providers.base import BaseProvider, ProviderConfig
from logillm.providers.openai import OpenAIProvider
from logillm.providers.anthropic import AnthropicProvider
from logillm.providers.google import GoogleProvider
from logillm.exceptions import ProviderError


class TestProviderFactory:
    """Test ProviderFactory functionality."""

    def test_factory_create_openai(self):
        """Test creating OpenAI provider."""
        provider = ProviderFactory.create(
            model="openai:gpt-4o-mini",
            api_key="test-openai-key"
        )
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "openai:gpt-4o-mini"
        assert provider.api_key == "test-openai-key"

    def test_factory_create_anthropic(self):
        """Test creating Anthropic provider."""
        provider = ProviderFactory.create(
            model="anthropic:claude-3-haiku",
            api_key="test-anthropic-key"
        )
        assert isinstance(provider, AnthropicProvider)
        assert provider.model == "anthropic:claude-3-haiku"
        assert provider.api_key == "test-anthropic-key"

    def test_factory_create_google(self):
        """Test creating Google provider."""
        provider = ProviderFactory.create(
            model="google:gemini-2.0-flash",
            api_key="test-google-key"
        )
        assert isinstance(provider, GoogleProvider)
        assert provider.model == "google:gemini-2.0-flash"
        assert provider.api_key == "test-google-key"

    def test_factory_create_with_config(self):
        """Test creating provider with ProviderConfig."""
        config = ProviderConfig(
            model="openai:gpt-4",
            api_key="config-key",
            base_url="https://custom.openai.com",
            model_settings={"temperature": 0.8}
        )

        provider = ProviderFactory.create(config=config)
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "openai:gpt-4"
        assert provider.api_key == "config-key"
        assert provider.base_url == "https://custom.openai.com"
        assert provider.model_settings["temperature"] == 0.8

    def test_factory_create_with_override(self):
        """Test creating provider with config and kwargs override."""
        config = ProviderConfig(
            model="openai:gpt-4",
            api_key="config-key",
            model_settings={"temperature": 0.5}
        )

        # Override with kwargs
        provider = ProviderFactory.create(
            config=config,
            api_key="override-key",
            temperature=0.9
        )
        assert provider.api_key == "override-key"
        assert provider.model_settings["temperature"] == 0.9

    def test_factory_create_unknown_provider(self):
        """Test error for unknown provider."""
        with pytest.raises(ValueError, match="Unknown provider: unknown"):
            ProviderFactory.create("unknown:model")

    def test_factory_create_default_provider(self):
        """Test creating default provider when no prefix."""
        # When no provider prefix, should default to OpenAI
        provider = ProviderFactory.create(
            model="gpt-4o-mini",
            api_key="test-key"
        )
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "gpt-4o-mini"

    @patch.dict(os.environ, {"OPENAI_API_KEY": "env-openai-key"})
    def test_factory_from_environment_openai(self):
        """Test creating provider from OpenAI environment."""
        provider = ProviderFactory.from_environment()
        assert isinstance(provider, OpenAIProvider)
        assert provider.api_key == "env-openai-key"
        assert "gpt" in provider.model  # Should have default model

    @patch.dict(os.environ, {
        "ANTHROPIC_API_KEY": "env-anthropic-key",
        "LOGILLM_ANTHROPIC_MODEL": "claude-3-opus"
    }, clear=True)
    def test_factory_from_environment_anthropic(self):
        """Test creating provider from Anthropic environment."""
        provider = ProviderFactory.from_environment()
        assert isinstance(provider, AnthropicProvider)
        assert provider.api_key == "env-anthropic-key"
        assert "claude-3-opus" in provider.model

    @patch.dict(os.environ, {
        "GOOGLE_API_KEY": "env-google-key",
        "LOGILLM_GOOGLE_MODEL": "gemini-pro"
    }, clear=True)
    def test_factory_from_environment_google(self):
        """Test creating provider from Google environment."""
        provider = ProviderFactory.from_environment()
        assert isinstance(provider, GoogleProvider)
        assert provider.api_key == "env-google-key"
        assert "gemini-pro" in provider.model

    @patch.dict(os.environ, {}, clear=True)
    def test_factory_from_environment_no_keys(self):
        """Test error when no API keys in environment."""
        with pytest.raises(ValueError, match="No provider API key found"):
            ProviderFactory.from_environment()

    @patch.dict(os.environ, {
        "OPENAI_API_KEY": "openai-key",
        "ANTHROPIC_API_KEY": "anthropic-key"
    })
    def test_factory_from_environment_priority(self):
        """Test provider priority when multiple keys exist."""
        # Should prefer OpenAI when multiple keys present
        provider = ProviderFactory.from_environment()
        assert isinstance(provider, OpenAIProvider)
        assert provider.api_key == "openai-key"

    def test_factory_register_custom_provider(self):
        """Test registering custom provider class."""
        class CustomProvider(BaseProvider):
            def _setup_pydantic_ai_model(self):
                pass
            def _get_provider_type(self):
                return "custom"

        ProviderFactory.register("custom", CustomProvider)

        provider = ProviderFactory.create(
            model="custom:my-model",
            api_key="custom-key"
        )
        assert isinstance(provider, CustomProvider)
        assert provider.model == "custom:my-model"

    def test_factory_list_providers(self):
        """Test listing available providers."""
        providers = ProviderFactory.list_providers()
        assert "openai" in providers
        assert "anthropic" in providers
        assert "google" in providers

    def test_factory_get_provider_class(self):
        """Test getting provider class by name."""
        cls = ProviderFactory.get_provider_class("openai")
        assert cls is OpenAIProvider

        cls = ProviderFactory.get_provider_class("anthropic")
        assert cls is AnthropicProvider

        cls = ProviderFactory.get_provider_class("google")
        assert cls is GoogleProvider

        with pytest.raises(ValueError, match="Unknown provider"):
            ProviderFactory.get_provider_class("unknown")

    def test_factory_create_with_azure(self):
        """Test creating Azure OpenAI provider."""
        provider = ProviderFactory.create(
            model="azure:gpt-4",
            api_key="azure-key",
            base_url="https://myazure.openai.azure.com",
            azure_endpoint="https://myazure.openai.azure.com",
            azure_deployment="my-deployment"
        )
        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "azure:gpt-4"
        assert provider.base_url == "https://myazure.openai.azure.com"
        assert provider.model_settings["azure_deployment"] == "my-deployment"

    def test_factory_create_with_groq(self):
        """Test creating Groq provider."""
        # Groq uses OpenAI-compatible API
        provider = ProviderFactory.create(
            model="groq:llama-3.3-70b",
            api_key="groq-key",
            base_url="https://api.groq.com/openai/v1"
        )
        assert isinstance(provider, OpenAIProvider)  # Uses OpenAI-compatible
        assert provider.model == "groq:llama-3.3-70b"
        assert provider.base_url == "https://api.groq.com/openai/v1"

    def test_factory_create_batch(self):
        """Test creating multiple providers."""
        configs = [
            ProviderConfig(model="openai:gpt-4", api_key="key1"),
            ProviderConfig(model="anthropic:claude-3", api_key="key2"),
            ProviderConfig(model="google:gemini-pro", api_key="key3")
        ]

        providers = ProviderFactory.create_batch(configs)
        assert len(providers) == 3
        assert isinstance(providers[0], OpenAIProvider)
        assert isinstance(providers[1], AnthropicProvider)
        assert isinstance(providers[2], GoogleProvider)

    @patch.dict(os.environ, {
        "LOGILLM_DEFAULT_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": "test-key"
    })
    def test_factory_default_provider_override(self):
        """Test overriding default provider via environment."""
        provider = ProviderFactory.get_default()
        assert isinstance(provider, AnthropicProvider)

    def test_factory_merge_configs(self):
        """Test merging configuration sources."""
        # Environment config
        env_config = {"api_key": "env-key", "temperature": 0.5}

        # File config
        file_config = ProviderConfig(
            model="openai:gpt-4",
            api_key="file-key",
            model_settings={"temperature": 0.7, "max_tokens": 1000}
        )

        # Runtime kwargs
        kwargs = {"temperature": 0.9, "top_p": 0.95}

        merged = ProviderFactory._merge_configs("openai", file_config, kwargs)

        # The merged config should have flattened model_settings for provider init
        # Runtime kwargs should override
        assert merged["temperature"] == 0.9
        assert merged["top_p"] == 0.95
        # File config preserved when not overridden
        assert merged["max_tokens"] == 1000
        # API key from file (since kwargs didn't override)
        assert merged["api_key"] == "file-key"

    def test_factory_validate_provider_string(self):
        """Test validating provider strings."""
        assert ProviderFactory.validate_provider_string("openai:gpt-4") is True
        assert ProviderFactory.validate_provider_string("anthropic:claude-3") is True
        assert ProviderFactory.validate_provider_string("google:gemini-pro") is True
        assert ProviderFactory.validate_provider_string("invalid:model") is False
        assert ProviderFactory.validate_provider_string("no-colon") is False
        assert ProviderFactory.validate_provider_string("") is False

    @pytest.mark.asyncio
    async def test_factory_create_and_test(self):
        """Test creating provider and testing it."""
        provider = ProviderFactory.create(
            model="openai:gpt-4",
            api_key="test-key"
        )

        # Mock the health check
        with patch.object(provider, 'health_check', return_value=True):
            is_healthy = await ProviderFactory.create_and_test(
                model="openai:gpt-4",
                api_key="test-key"
            )
            assert is_healthy is True

    def test_factory_get_provider_for_task(self):
        """Test getting optimal provider for task."""
        from logillm.providers.registry import ModelRegistry, ModelEntry, ModelCapabilities, ModelPricing, ModelTier, ProviderType

        # Populate registry with test models
        ModelRegistry.clear()
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4-vision",
            display_name="GPT-4 Vision",
            capabilities=ModelCapabilities(supports_vision=True, supports_tools=True),
            pricing=ModelPricing(input_price_per_1m=0.01, output_price_per_1m=0.03),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.ANTHROPIC,
            model_name="claude-3-vision",
            display_name="Claude 3 Vision",
            capabilities=ModelCapabilities(supports_vision=True, supports_tools=True),
            pricing=ModelPricing(input_price_per_1m=0.008, output_price_per_1m=0.024),
            tier=ModelTier.LARGE
        ))
        ModelRegistry.register(ModelEntry(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            display_name="GPT-4",
            capabilities=ModelCapabilities(supports_tools=True),
            pricing=ModelPricing(input_price_per_1m=0.01, output_price_per_1m=0.03),
            tier=ModelTier.LARGE
        ))

        # Task requiring vision
        provider = ProviderFactory.get_provider_for_task(
            task_type="vision",
            api_keys={"openai": "key1", "anthropic": "key2"}
        )
        assert provider is not None
        # Should pick a provider that supports vision

        # Task requiring tools
        provider = ProviderFactory.get_provider_for_task(
            task_type="tools",
            api_keys={"openai": "key1"}
        )
        assert isinstance(provider, OpenAIProvider)

        # Clear registry after test
        ModelRegistry.clear()

    def test_factory_config_inheritance(self):
        """Test configuration inheritance."""
        # Base config
        base_config = ProviderConfig(
            model="openai:gpt-4",
            api_key="base-key",
            model_settings={"temperature": 0.5, "max_tokens": 1000}
        )

        # Override config
        override = {"temperature": 0.8}

        provider = ProviderFactory.create(
            config=base_config,
            **override
        )

        # Should inherit base config but override temperature
        assert provider.model_settings["temperature"] == 0.8
        assert provider.model_settings["max_tokens"] == 1000
        assert provider.api_key == "base-key"


class TestAutoDetection:
    """Test auto-detection functionality."""

    @patch.dict(os.environ, {
        "OPENAI_API_KEY": "openai-key",
        "OPENAI_BASE_URL": "https://custom.openai.com"
    })
    def test_auto_detect_openai_with_base_url(self):
        """Test auto-detecting OpenAI with custom base URL."""
        provider_type, config = auto_detect_provider()
        assert provider_type == "openai"
        assert config["api_key"] == "openai-key"
        assert config["base_url"] == "https://custom.openai.com"

    @patch.dict(os.environ, {
        "AZURE_OPENAI_API_KEY": "azure-key",
        "AZURE_OPENAI_ENDPOINT": "https://myazure.openai.azure.com"
    })
    def test_auto_detect_azure(self):
        """Test auto-detecting Azure OpenAI."""
        provider_type, config = auto_detect_provider()
        assert provider_type == "azure"
        assert config["api_key"] == "azure-key"
        assert config["azure_endpoint"] == "https://myazure.openai.azure.com"

    @patch.dict(os.environ, {
        "GROQ_API_KEY": "groq-key"
    })
    def test_auto_detect_groq(self):
        """Test auto-detecting Groq."""
        provider_type, config = auto_detect_provider()
        assert provider_type == "groq"
        assert config["api_key"] == "groq-key"
        assert config["base_url"] == "https://api.groq.com/openai/v1"

    @patch.dict(os.environ, {}, clear=True)
    def test_auto_detect_none(self):
        """Test auto-detect with no provider configuration."""
        provider_type, config = auto_detect_provider()
        assert provider_type is None
        assert config == {}