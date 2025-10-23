"""
Unit tests for provider configuration classes.

This module tests provider-specific configurations including OpenAI,
Anthropic, Google, custom providers, and the provider registry.
"""

from pathlib import Path

import pytest
from pydantic import SecretStr
from pydantic import ValidationError as PydanticValidationError

from logillm.config.providers import (
    AnthropicConfig,
    AuthenticationType,
    BaseProviderConfig,
    CustomProviderConfig,
    GoogleConfig,
    MockProviderConfig,
    OpenAIConfig,
    ProviderRegistry,
    ProviderType,
)


class TestEnums:
    """Test provider-related enums."""

    @pytest.mark.unit
    def test_provider_type_enum(self):
        """Test ProviderType enum values."""
        types = [
            ProviderType.OPENAI,
            ProviderType.ANTHROPIC,
            ProviderType.GOOGLE,
            ProviderType.CUSTOM,
            ProviderType.MOCK,
        ]

        assert len(types) == len(set(types))
        assert ProviderType.OPENAI == "openai"
        assert ProviderType.ANTHROPIC == "anthropic"

    @pytest.mark.unit
    def test_authentication_type_enum(self):
        """Test AuthenticationType enum values."""
        types = [
            AuthenticationType.API_KEY,
            AuthenticationType.OAUTH,
            AuthenticationType.SERVICE_ACCOUNT,
            AuthenticationType.BEARER_TOKEN,
        ]

        assert len(types) == len(set(types))
        assert AuthenticationType.API_KEY == "api_key"


class TestBaseProviderConfig:
    """Test BaseProviderConfig class."""

    @pytest.mark.unit
    def test_initialization_with_required_fields(self):
        """Test BaseProviderConfig initialization with required fields."""
        config = BaseProviderConfig(provider_type=ProviderType.OPENAI)

        assert config.provider_type == ProviderType.OPENAI
        assert config.auth_type == AuthenticationType.API_KEY
        assert config.api_key is None
        assert config.base_url is None
        assert config.timeout == 30.0
        assert config.max_retries == 3
        assert config.retry_delay == 1.0
        assert config.requests_per_minute == 60
        assert config.default_model is None
        assert config.available_models == []

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test BaseProviderConfig with custom values."""
        config = BaseProviderConfig(
            provider_type=ProviderType.CUSTOM,
            auth_type=AuthenticationType.BEARER_TOKEN,
            api_key=SecretStr("test-key"),
            base_url="https://api.example.com",
            timeout=60.0,
            max_retries=5,
            retry_delay=2.0,
            requests_per_minute=120,
            default_model="test-model",
            available_models=["model1", "model2"],
        )

        assert config.provider_type == ProviderType.CUSTOM
        assert config.auth_type == AuthenticationType.BEARER_TOKEN
        assert config.api_key.get_secret_value() == "test-key"
        assert config.base_url == "https://api.example.com"
        assert config.timeout == 60.0
        assert config.max_retries == 5
        assert config.retry_delay == 2.0
        assert config.requests_per_minute == 120
        assert config.default_model == "test-model"
        assert config.available_models == ["model1", "model2"]

    @pytest.mark.unit
    def test_timeout_validation(self):
        """Test timeout validation bounds."""
        # Valid values
        config = BaseProviderConfig(provider_type=ProviderType.MOCK, timeout=1.0)
        assert config.timeout == 1.0

        config = BaseProviderConfig(provider_type=ProviderType.MOCK, timeout=300.0)
        assert config.timeout == 300.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, timeout=0.9)

        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, timeout=300.1)

    @pytest.mark.unit
    def test_max_retries_validation(self):
        """Test max retries validation bounds."""
        # Valid values
        config = BaseProviderConfig(provider_type=ProviderType.MOCK, max_retries=0)
        assert config.max_retries == 0

        config = BaseProviderConfig(provider_type=ProviderType.MOCK, max_retries=10)
        assert config.max_retries == 10

        # Invalid values
        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, max_retries=-1)

        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, max_retries=11)

    @pytest.mark.unit
    def test_retry_delay_validation(self):
        """Test retry delay validation bounds."""
        # Valid values
        config = BaseProviderConfig(provider_type=ProviderType.MOCK, retry_delay=0.1)
        assert config.retry_delay == 0.1

        config = BaseProviderConfig(provider_type=ProviderType.MOCK, retry_delay=60.0)
        assert config.retry_delay == 60.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, retry_delay=0.09)

        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, retry_delay=60.1)

    @pytest.mark.unit
    def test_requests_per_minute_validation(self):
        """Test requests per minute validation bounds."""
        # Valid values
        config = BaseProviderConfig(provider_type=ProviderType.MOCK, requests_per_minute=1)
        assert config.requests_per_minute == 1

        config = BaseProviderConfig(provider_type=ProviderType.MOCK, requests_per_minute=10000)
        assert config.requests_per_minute == 10000

        # Invalid values
        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, requests_per_minute=0)

        with pytest.raises(PydanticValidationError):
            BaseProviderConfig(provider_type=ProviderType.MOCK, requests_per_minute=10001)


class TestOpenAIConfig:
    """Test OpenAIConfig class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test OpenAI config with default values."""
        config = OpenAIConfig()

        assert config.provider_type == ProviderType.OPENAI
        assert config.base_url == "https://api.openai.com/v1"
        assert config.default_model == "gpt-5-mini"
        assert "gpt-4" in config.available_models
        assert "gpt-3.5-turbo" in config.available_models
        assert config.organization is None
        assert config.project is None
        assert config.use_azure is False
        assert config.azure_endpoint is None
        assert config.azure_api_version == "2024-02-15-preview"
        assert config.max_input_tokens == 128000
        assert config.max_output_tokens == 4096
        assert config.token_buffer == 100

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test OpenAI config with custom values."""
        available_models = ["gpt-4", "gpt-3.5-turbo"]

        config = OpenAIConfig(
            api_key=SecretStr("test-openai-key"),
            default_model="gpt-3.5-turbo",
            available_models=available_models,
            organization="test-org",
            project="test-project",
            use_azure=True,
            azure_endpoint="https://test.openai.azure.com",
            azure_api_version="2023-12-01-preview",
            max_input_tokens=64000,
            max_output_tokens=2048,
            token_buffer=50,
        )

        assert config.api_key.get_secret_value() == "test-openai-key"
        assert config.default_model == "gpt-3.5-turbo"
        assert config.available_models == available_models
        assert config.organization == "test-org"
        assert config.project == "test-project"
        assert config.use_azure is True
        assert config.azure_endpoint == "https://test.openai.azure.com"
        assert config.azure_api_version == "2023-12-01-preview"
        assert config.max_input_tokens == 64000
        assert config.max_output_tokens == 2048
        assert config.token_buffer == 50

    @pytest.mark.unit
    def test_token_limits_validation(self):
        """Test token limits validation."""
        # Valid values
        config = OpenAIConfig(max_input_tokens=1, max_output_tokens=1, token_buffer=0)
        assert config.max_input_tokens == 1
        assert config.max_output_tokens == 1
        assert config.token_buffer == 0

        config = OpenAIConfig(max_input_tokens=2000000, max_output_tokens=100000, token_buffer=1000)
        assert config.max_input_tokens == 2000000
        assert config.max_output_tokens == 100000
        assert config.token_buffer == 1000

        # Invalid values
        with pytest.raises(PydanticValidationError):
            OpenAIConfig(max_input_tokens=0)

        with pytest.raises(PydanticValidationError):
            OpenAIConfig(max_output_tokens=100001)

        with pytest.raises(PydanticValidationError):
            OpenAIConfig(token_buffer=-1)


class TestAnthropicConfig:
    """Test AnthropicConfig class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test Anthropic config with default values."""
        config = AnthropicConfig()

        assert config.provider_type == ProviderType.ANTHROPIC
        assert config.base_url == "https://api.anthropic.com"
        assert config.default_model == "claude-sonnet-4-20250514"
        assert "claude-3-haiku-20240307" in config.available_models
        assert "claude-opus-4-1-20250805" in config.available_models
        assert config.anthropic_version == "2023-06-01"
        assert config.max_tokens == 4096
        assert config.context_window == 200000
        assert config.safety_settings == {}

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test Anthropic config with custom values."""
        available_models = ["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"]
        safety_settings = {"filter_level": "strict", "block_harmful": True}

        config = AnthropicConfig(
            api_key=SecretStr("test-anthropic-key"),
            default_model="claude-sonnet-4-20250514",
            available_models=available_models,
            anthropic_version="2023-07-01",
            max_tokens=2048,
            context_window=100000,
            safety_settings=safety_settings,
        )

        assert config.api_key.get_secret_value() == "test-anthropic-key"
        assert config.default_model == "claude-sonnet-4-20250514"
        assert config.available_models == available_models
        assert config.anthropic_version == "2023-07-01"
        assert config.max_tokens == 2048
        assert config.context_window == 100000
        assert config.safety_settings == safety_settings

    @pytest.mark.unit
    def test_max_tokens_validation(self):
        """Test max tokens validation."""
        # Valid values
        config = AnthropicConfig(max_tokens=1)
        assert config.max_tokens == 1

        config = AnthropicConfig(max_tokens=8192)
        assert config.max_tokens == 8192

        # Invalid values
        with pytest.raises(PydanticValidationError):
            AnthropicConfig(max_tokens=0)

        with pytest.raises(PydanticValidationError):
            AnthropicConfig(max_tokens=8193)

    @pytest.mark.unit
    def test_context_window_validation(self):
        """Test context window validation."""
        # Valid values
        config = AnthropicConfig(context_window=1000)
        assert config.context_window == 1000

        config = AnthropicConfig(context_window=1000000)
        assert config.context_window == 1000000

        # Invalid values
        with pytest.raises(PydanticValidationError):
            AnthropicConfig(context_window=999)

        with pytest.raises(PydanticValidationError):
            AnthropicConfig(context_window=1000001)


class TestGoogleConfig:
    """Test GoogleConfig class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test Google config with default values."""
        config = GoogleConfig()

        assert config.provider_type == ProviderType.GOOGLE
        assert config.base_url == "https://generativelanguage.googleapis.com"
        assert config.default_model == "gemini-2.5-flash"
        assert "gemini-pro" in config.available_models
        assert "gemini-pro-vision" in config.available_models
        assert config.api_version == "v1"
        assert config.service_account_file is None
        assert config.project_id is None
        assert config.location == "us-central1"

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test Google config with custom values."""
        service_account_file = Path("/path/to/service-account.json")
        available_models = ["gemini-pro", "gemini-ultra"]

        config = GoogleConfig(
            api_key=SecretStr("test-google-key"),
            default_model="gemini-ultra",
            available_models=available_models,
            api_version="v2",
            service_account_file=service_account_file,
            project_id="test-project-123",
            location="europe-west1",
        )

        assert config.api_key.get_secret_value() == "test-google-key"
        assert config.default_model == "gemini-ultra"
        assert config.available_models == available_models
        assert config.api_version == "v2"
        assert config.service_account_file == service_account_file
        assert config.project_id == "test-project-123"
        assert config.location == "europe-west1"


class TestCustomProviderConfig:
    """Test CustomProviderConfig class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test custom provider config with required fields."""
        config = CustomProviderConfig(provider_name="test-provider")

        assert config.provider_type == ProviderType.CUSTOM
        assert config.provider_name == "test-provider"
        assert config.endpoints == {}
        assert config.headers == {}
        assert config.auth_header == "Authorization"
        assert config.auth_prefix == "Bearer"
        assert config.request_format == "openai"
        assert config.response_format == "openai"
        assert config.custom_parameters == {}

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test custom provider config with all fields."""
        endpoints = {"completions": "/v1/completions", "embeddings": "/v1/embeddings"}
        headers = {"User-Agent": "LogiLLM/3.0", "X-Client": "test"}
        custom_parameters = {"temperature": 0.7, "model_version": "latest"}

        config = CustomProviderConfig(
            provider_name="my-custom-provider",
            api_key=SecretStr("custom-api-key"),
            base_url="https://api.mycustom.com",
            endpoints=endpoints,
            headers=headers,
            auth_header="X-API-Key",
            auth_prefix="",
            request_format="anthropic",
            response_format="custom",
            custom_parameters=custom_parameters,
        )

        assert config.provider_name == "my-custom-provider"
        assert config.api_key.get_secret_value() == "custom-api-key"
        assert config.base_url == "https://api.mycustom.com"
        assert config.endpoints == endpoints
        assert config.headers == headers
        assert config.auth_header == "X-API-Key"
        assert config.auth_prefix == ""
        assert config.request_format == "anthropic"
        assert config.response_format == "custom"
        assert config.custom_parameters == custom_parameters


class TestMockProviderConfig:
    """Test MockProviderConfig class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test mock provider config with default values."""
        config = MockProviderConfig()

        assert config.provider_type == ProviderType.MOCK
        assert config.response_delay == 0.1
        assert config.error_rate == 0.0
        assert config.default_response == "This is a mock response from the testing provider."
        assert config.cost_per_input_token == 0.0
        assert config.cost_per_output_token == 0.0

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test mock provider config with custom values."""
        config = MockProviderConfig(
            response_delay=0.5,
            error_rate=0.1,
            default_response="Custom mock response",
            cost_per_input_token=0.001,
            cost_per_output_token=0.002,
        )

        assert config.response_delay == 0.5
        assert config.error_rate == 0.1
        assert config.default_response == "Custom mock response"
        assert config.cost_per_input_token == 0.001
        assert config.cost_per_output_token == 0.002

    @pytest.mark.unit
    def test_response_delay_validation(self):
        """Test response delay validation."""
        # Valid values
        config = MockProviderConfig(response_delay=0.0)
        assert config.response_delay == 0.0

        config = MockProviderConfig(response_delay=10.0)
        assert config.response_delay == 10.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            MockProviderConfig(response_delay=-0.1)

        with pytest.raises(PydanticValidationError):
            MockProviderConfig(response_delay=10.1)

    @pytest.mark.unit
    def test_error_rate_validation(self):
        """Test error rate validation."""
        # Valid values
        config = MockProviderConfig(error_rate=0.0)
        assert config.error_rate == 0.0

        config = MockProviderConfig(error_rate=1.0)
        assert config.error_rate == 1.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            MockProviderConfig(error_rate=-0.1)

        with pytest.raises(PydanticValidationError):
            MockProviderConfig(error_rate=1.1)

    @pytest.mark.unit
    def test_cost_validation(self):
        """Test cost per token validation."""
        # Valid values
        config = MockProviderConfig(cost_per_input_token=0.0, cost_per_output_token=0.0)
        assert config.cost_per_input_token == 0.0
        assert config.cost_per_output_token == 0.0

        config = MockProviderConfig(cost_per_input_token=1.0, cost_per_output_token=2.0)
        assert config.cost_per_input_token == 1.0
        assert config.cost_per_output_token == 2.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            MockProviderConfig(cost_per_input_token=-0.1)

        with pytest.raises(PydanticValidationError):
            MockProviderConfig(cost_per_output_token=-0.1)


class TestProviderRegistry:
    """Test ProviderRegistry class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test provider registry with default values."""
        registry = ProviderRegistry()

        assert registry.openai is None
        assert registry.anthropic is None
        assert registry.google is None
        assert registry.custom_providers == {}
        assert registry.mock is None
        assert registry.default_provider == ProviderType.OPENAI
        assert registry.fallback_providers == []
        assert registry.load_balancing_enabled is False
        assert registry.health_check_enabled is True
        assert registry.health_check_interval == 300

    @pytest.mark.unit
    def test_custom_initialization(
        self, openai_config, anthropic_config, custom_provider_config, mock_provider_config
    ):
        """Test provider registry with custom providers."""
        custom_providers = {"my-custom": custom_provider_config}
        fallback_providers = [ProviderType.ANTHROPIC, ProviderType.MOCK]

        registry = ProviderRegistry(
            openai=openai_config,
            anthropic=anthropic_config,
            custom_providers=custom_providers,
            mock=mock_provider_config,
            default_provider=ProviderType.ANTHROPIC,
            fallback_providers=fallback_providers,
            load_balancing_enabled=True,
            health_check_enabled=False,
            health_check_interval=600,
        )

        assert registry.openai == openai_config
        assert registry.anthropic == anthropic_config
        assert registry.custom_providers == custom_providers
        assert registry.mock == mock_provider_config
        assert registry.default_provider == ProviderType.ANTHROPIC
        assert registry.fallback_providers == fallback_providers
        assert registry.load_balancing_enabled is True
        assert registry.health_check_enabled is False
        assert registry.health_check_interval == 600

    @pytest.mark.unit
    def test_health_check_interval_validation(self):
        """Test health check interval validation."""
        # Valid values
        registry = ProviderRegistry(health_check_interval=60)
        assert registry.health_check_interval == 60

        registry = ProviderRegistry(health_check_interval=3600)
        assert registry.health_check_interval == 3600

        # Invalid values
        with pytest.raises(PydanticValidationError):
            ProviderRegistry(health_check_interval=59)

        with pytest.raises(PydanticValidationError):
            ProviderRegistry(health_check_interval=3601)

    @pytest.mark.unit
    def test_get_provider_config_openai(self, openai_config):
        """Test getting OpenAI provider config."""
        registry = ProviderRegistry(openai=openai_config)

        result = registry.get_provider_config(ProviderType.OPENAI)
        assert result == openai_config

        # Test non-existent provider
        result = registry.get_provider_config(ProviderType.ANTHROPIC)
        assert result is None

    @pytest.mark.unit
    def test_get_provider_config_custom(self, custom_provider_config):
        """Test getting custom provider config."""
        custom_providers = {"my-provider": custom_provider_config}
        registry = ProviderRegistry(custom_providers=custom_providers)

        result = registry.get_provider_config(ProviderType.CUSTOM, "my-provider")
        assert result == custom_provider_config

        # Test non-existent custom provider
        result = registry.get_provider_config(ProviderType.CUSTOM, "non-existent")
        assert result is None

        # Test custom without name
        result = registry.get_provider_config(ProviderType.CUSTOM)
        assert result is None

    @pytest.mark.unit
    def test_list_available_providers_empty(self):
        """Test listing providers when none are configured."""
        registry = ProviderRegistry()

        available = registry.list_available_providers()
        assert available == []

    @pytest.mark.unit
    def test_list_available_providers_with_keys(
        self, openai_config, anthropic_config, mock_provider_config
    ):
        """Test listing providers with API keys."""
        registry = ProviderRegistry(
            openai=openai_config, anthropic=anthropic_config, mock=mock_provider_config
        )

        available = registry.list_available_providers()

        # Should include providers with API keys and mock
        assert ProviderType.OPENAI in available
        assert ProviderType.ANTHROPIC in available
        assert ProviderType.MOCK in available

    @pytest.mark.unit
    def test_list_available_providers_with_google_service_account(self, google_config):
        """Test listing Google provider with service account."""
        # Test with service account file
        google_config.api_key = None
        google_config.service_account_file = Path("/path/to/service-account.json")

        registry = ProviderRegistry(google=google_config)
        available = registry.list_available_providers()

        assert ProviderType.GOOGLE in available

    @pytest.mark.unit
    def test_list_available_providers_with_custom(self, custom_provider_config):
        """Test listing custom providers."""
        custom_providers = {"provider1": custom_provider_config}
        registry = ProviderRegistry(custom_providers=custom_providers)

        available = registry.list_available_providers()
        assert ProviderType.CUSTOM in available

    @pytest.mark.unit
    def test_validate_provider_config_openai(self, openai_config):
        """Test validating OpenAI provider config."""
        registry = ProviderRegistry(openai=openai_config)

        # Should be valid with API key
        assert registry.validate_provider_config(ProviderType.OPENAI) is True

        # Should be invalid without API key
        openai_config.api_key = None
        assert registry.validate_provider_config(ProviderType.OPENAI) is False

        # Should be invalid if not configured
        registry = ProviderRegistry()
        assert registry.validate_provider_config(ProviderType.OPENAI) is False

    @pytest.mark.unit
    def test_validate_provider_config_anthropic(self, anthropic_config):
        """Test validating Anthropic provider config."""
        registry = ProviderRegistry(anthropic=anthropic_config)

        # Should be valid with API key
        assert registry.validate_provider_config(ProviderType.ANTHROPIC) is True

        # Should be invalid without API key
        anthropic_config.api_key = None
        assert registry.validate_provider_config(ProviderType.ANTHROPIC) is False

    @pytest.mark.unit
    def test_validate_provider_config_google(self, google_config):
        """Test validating Google provider config."""
        registry = ProviderRegistry(google=google_config)

        # Should be valid with API key
        assert registry.validate_provider_config(ProviderType.GOOGLE) is True

        # Should be valid with service account file
        google_config.api_key = None
        google_config.service_account_file = Path("/path/to/service-account.json")
        assert registry.validate_provider_config(ProviderType.GOOGLE) is True

        # Should be invalid without either
        google_config.service_account_file = None
        assert registry.validate_provider_config(ProviderType.GOOGLE) is False

    @pytest.mark.unit
    def test_validate_provider_config_custom(self, custom_provider_config):
        """Test validating custom provider config."""
        custom_providers = {"test": custom_provider_config}
        registry = ProviderRegistry(custom_providers=custom_providers)

        # Should be valid with API key
        assert registry.validate_provider_config(ProviderType.CUSTOM, "test") is True

        # Should be valid with custom parameters even without API key
        custom_provider_config.api_key = None
        custom_provider_config.custom_parameters = {"auth": "bearer_token"}
        assert registry.validate_provider_config(ProviderType.CUSTOM, "test") is True

        # Should be invalid without API key or custom parameters
        custom_provider_config.custom_parameters = {}
        assert registry.validate_provider_config(ProviderType.CUSTOM, "test") is False

    @pytest.mark.unit
    def test_validate_provider_config_mock(self, mock_provider_config):
        """Test validating mock provider config."""
        registry = ProviderRegistry(mock=mock_provider_config)

        # Mock provider should always be valid
        assert registry.validate_provider_config(ProviderType.MOCK) is True


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    @pytest.mark.unit
    def test_secret_str_handling(self):
        """Test SecretStr handling in provider configs."""
        config = OpenAIConfig(api_key=SecretStr("secret-key"))

        # Should not expose secret in string representation
        config_str = str(config)
        assert "secret-key" not in config_str
        assert "**********" in config_str or "SecretStr" in config_str

        # Should be accessible via get_secret_value()
        assert config.api_key.get_secret_value() == "secret-key"

    @pytest.mark.unit
    def test_empty_model_lists(self):
        """Test provider configs with empty model lists."""
        config = OpenAIConfig(available_models=[])
        assert config.available_models == []

        # Default model should still work
        assert config.default_model == "gpt-5-mini"

    @pytest.mark.unit
    def test_extreme_token_values(self):
        """Test extreme but valid token values."""
        config = OpenAIConfig(max_input_tokens=2000000, max_output_tokens=100000, token_buffer=1000)
        assert config.max_input_tokens == 2000000
        assert config.max_output_tokens == 100000
        assert config.token_buffer == 1000

    @pytest.mark.unit
    def test_unicode_in_provider_configs(self):
        """Test Unicode characters in provider configurations."""
        config = CustomProviderConfig(provider_name="测试提供商", default_model="模型-αβγ")
        assert config.provider_name == "测试提供商"
        assert config.default_model == "模型-αβγ"

    @pytest.mark.unit
    def test_very_long_strings(self):
        """Test very long strings in provider configurations."""
        long_url = "https://api." + "very-long-domain" * 100 + ".com"
        config = CustomProviderConfig(provider_name="test", base_url=long_url)
        assert config.base_url == long_url

    @pytest.mark.unit
    def test_special_characters_in_headers(self):
        """Test special characters in custom headers."""
        headers = {
            "X-Custom-Header": "value-with-special-chars!@#$%",
            "Content-Type": "application/json; charset=utf-8",
        }
        config = CustomProviderConfig(provider_name="test", headers=headers)
        assert config.headers == headers

    @pytest.mark.unit
    def test_provider_registry_with_all_none(self):
        """Test provider registry with all providers as None."""
        registry = ProviderRegistry(
            openai=None, anthropic=None, google=None, custom_providers={}, mock=None
        )

        assert registry.list_available_providers() == []

        for provider_type in ProviderType:
            if provider_type == ProviderType.CUSTOM:
                assert registry.get_provider_config(provider_type, "test") is None
            else:
                assert registry.get_provider_config(provider_type) is None


@pytest.mark.unit
class TestIntegrationScenarios:
    """Test integration scenarios within providers module."""

    def test_complete_provider_setup(
        self, openai_config, anthropic_config, google_config, mock_provider_config
    ):
        """Test complete provider registry setup."""
        custom_config = CustomProviderConfig(
            provider_name="local-llm",
            base_url="http://localhost:8080",
            api_key=SecretStr("local-key"),
        )

        registry = ProviderRegistry(
            openai=openai_config,
            anthropic=anthropic_config,
            google=google_config,
            custom_providers={"local-llm": custom_config},
            mock=mock_provider_config,
            default_provider=ProviderType.OPENAI,
            fallback_providers=[ProviderType.ANTHROPIC, ProviderType.MOCK],
        )

        # Verify all providers are accessible
        assert registry.get_provider_config(ProviderType.OPENAI) == openai_config
        assert registry.get_provider_config(ProviderType.ANTHROPIC) == anthropic_config
        assert registry.get_provider_config(ProviderType.GOOGLE) == google_config
        assert registry.get_provider_config(ProviderType.CUSTOM, "local-llm") == custom_config
        assert registry.get_provider_config(ProviderType.MOCK) == mock_provider_config

        # Verify provider validation
        assert registry.validate_provider_config(ProviderType.OPENAI)
        assert registry.validate_provider_config(ProviderType.ANTHROPIC)
        assert registry.validate_provider_config(ProviderType.GOOGLE)
        assert registry.validate_provider_config(ProviderType.CUSTOM, "local-llm")
        assert registry.validate_provider_config(ProviderType.MOCK)

        # Verify available providers list
        available = registry.list_available_providers()
        expected_providers = [
            ProviderType.OPENAI,
            ProviderType.ANTHROPIC,
            ProviderType.GOOGLE,
            ProviderType.CUSTOM,
            ProviderType.MOCK,
        ]
        for provider in expected_providers:
            assert provider in available

    def test_provider_configuration_serialization(self, openai_config):
        """Test provider configuration serialization."""
        registry = ProviderRegistry(openai=openai_config)

        # Serialize to dict
        registry_dict = registry.model_dump()

        # Should contain provider config
        assert "openai" in registry_dict
        assert registry_dict["default_provider"] == "openai"

        # Recreate from dict
        new_registry = ProviderRegistry(**registry_dict)

        # Should match original
        assert new_registry.default_provider == registry.default_provider
        assert new_registry.openai.default_model == openai_config.default_model

    def test_fallback_provider_logic(self, openai_config, anthropic_config, mock_provider_config):
        """Test fallback provider configuration."""
        registry = ProviderRegistry(
            openai=openai_config,
            anthropic=anthropic_config,
            mock=mock_provider_config,
            default_provider=ProviderType.OPENAI,
            fallback_providers=[ProviderType.ANTHROPIC, ProviderType.MOCK],
        )

        # Primary provider should be available
        assert registry.validate_provider_config(ProviderType.OPENAI)

        # Fallback providers should also be available
        for fallback in registry.fallback_providers:
            if fallback != ProviderType.CUSTOM:
                assert registry.validate_provider_config(fallback)

    def test_provider_health_check_configuration(self):
        """Test provider health check configuration."""
        registry = ProviderRegistry(health_check_enabled=True, health_check_interval=120)

        assert registry.health_check_enabled is True
        assert registry.health_check_interval == 120

        # Test disabling health checks
        registry = ProviderRegistry(health_check_enabled=False)
        assert registry.health_check_enabled is False
