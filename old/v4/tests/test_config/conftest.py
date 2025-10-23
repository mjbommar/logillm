"""
Shared fixtures for configuration tests.

This module provides common fixtures and test utilities for all
configuration-related tests in LogiLLM v3.
"""

import os
import tempfile
from collections.abc import Generator
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from logillm.config.app import (
    ApplicationConfig,
    CacheBackend,
    LoggingConfig,
    LoggingFormat,
    PerformanceConfig,
    SecurityConfig,
    SecurityLevel,
)
from logillm.config.base import (
    ConfigurationProfile,
    Environment,
    LogLevel,
)
from logillm.config.hyperparameters import (
    HyperparameterConfig,
    HyperparameterConstraint,
    HyperparameterType,
    ModelHyperparameters,
    OptimizationHyperparameters,
    OptimizationStrategy,
    PerformanceHyperparameters,
)
from logillm.config.loaders import (
    EnvironmentLoader,
    FileLoader,
    MultiSourceLoader,
    ProfileLoader,
)
from logillm.config.manager import ConfigurationManager
from logillm.config.providers import (
    AnthropicConfig,
    CustomProviderConfig,
    GoogleConfig,
    MockProviderConfig,
    OpenAIConfig,
    ProviderRegistry,
    ProviderType,
)


# Base configuration fixtures
@pytest.fixture
def sample_env_vars() -> Dict[str, str]:
    """Sample environment variables for testing."""
    return {
        "LOGILLM_DEBUG": "true",
        "LOGILLM_ENVIRONMENT": "development",
        "LOGILLM_APP_NAME": "TestApp",
        "LOGILLM_LOGGING_LEVEL": "DEBUG",
        "LOGILLM_LOGGING_CONSOLE_ENABLED": "true",
        "LOGILLM_SECURITY_REQUIRE_API_KEY": "false",
        "LOGILLM_PROVIDERS_DEFAULT_PROVIDER": "mock",
    }


@pytest.fixture
def mock_environment(sample_env_vars: Dict[str, str]) -> Generator[None, None, None]:
    """Mock environment variables for testing."""
    with patch.dict(os.environ, sample_env_vars, clear=False):
        yield


@pytest.fixture
def temp_config_dir() -> Generator[Path, None, None]:
    """Temporary directory for configuration files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def sample_yaml_config() -> str:
    """Sample YAML configuration content."""
    return """
debug: true
environment: development
app_name: "LogiLLM Test"
config_version: "3.0.0"

logging:
  level: DEBUG
  format: text
  console_enabled: true
  file_enabled: false
  track_performance: true

security:
  security_level: medium
  require_api_key: false
  rate_limit_enabled: true
  requests_per_minute: 100

performance:
  cache_backend: memory
  cache_max_size_mb: 256
  max_background_workers: 4

providers:
  default_provider: mock
  mock:
    response_delay: 0.1
    error_rate: 0.0
    default_response: "Test response"

hyperparameters:
  model:
    temperature: 0.8
    max_tokens: 1024
    top_p: 0.9
  optimization:
    max_iterations: 50
    convergence_threshold: 0.01
    search_strategy: bayesian
  performance:
    batch_size: 16
    max_concurrent_requests: 5
"""


@pytest.fixture
def sample_json_config() -> str:
    """Sample JSON configuration content."""
    return """{
  "debug": false,
  "environment": "production",
  "app_name": "LogiLLM Production",
  "logging": {
    "level": "INFO",
    "format": "json",
    "console_enabled": false,
    "file_enabled": true
  },
  "security": {
    "security_level": "high",
    "require_api_key": true,
    "audit_logging_enabled": true
  },
  "providers": {
    "default_provider": "openai",
    "openai": {
      "api_key": "test-key",
      "default_model": "gpt-5-mini",
      "max_retries": 3
    }
  }
}"""


@pytest.fixture
def yaml_config_file(temp_config_dir: Path, sample_yaml_config: str) -> Path:
    """Create a temporary YAML configuration file."""
    config_file = temp_config_dir / "config.yaml"
    config_file.write_text(sample_yaml_config)
    return config_file


@pytest.fixture
def json_config_file(temp_config_dir: Path, sample_json_config: str) -> Path:
    """Create a temporary JSON configuration file."""
    config_file = temp_config_dir / "config.json"
    config_file.write_text(sample_json_config)
    return config_file


# Application config fixtures
@pytest.fixture
def logging_config() -> LoggingConfig:
    """Sample logging configuration."""
    return LoggingConfig(
        level=LogLevel.DEBUG,
        format=LoggingFormat.TEXT,
        console_enabled=True,
        file_enabled=False,
        track_performance=True,
        slow_request_threshold_seconds=2.0,
    )


@pytest.fixture
def security_config() -> SecurityConfig:
    """Sample security configuration."""
    return SecurityConfig(
        security_level=SecurityLevel.MEDIUM,
        require_api_key=False,
        rate_limit_enabled=True,
        requests_per_minute=100,
        audit_logging_enabled=True,
    )


@pytest.fixture
def performance_config() -> PerformanceConfig:
    """Sample performance configuration."""
    return PerformanceConfig(
        cache_backend=CacheBackend.MEMORY,
        cache_max_size_mb=256,
        max_background_workers=4,
        connection_pool_size=10,
    )


@pytest.fixture
def app_config(
    logging_config: LoggingConfig,
    security_config: SecurityConfig,
    performance_config: PerformanceConfig,
) -> ApplicationConfig:
    """Sample application configuration."""
    return ApplicationConfig(
        app_name="Test App",
        debug=True,
        environment=Environment.DEVELOPMENT,
        logging=logging_config,
        security=security_config,
        performance=performance_config,
    )


# Hyperparameter fixtures
@pytest.fixture
def model_hyperparameters() -> ModelHyperparameters:
    """Sample model hyperparameters."""
    return ModelHyperparameters(
        temperature=0.7, top_p=0.9, max_tokens=1024, reasoning_depth=3, confidence_threshold=0.8
    )


@pytest.fixture
def optimization_hyperparameters() -> OptimizationHyperparameters:
    """Sample optimization hyperparameters."""
    return OptimizationHyperparameters(
        max_iterations=100,
        convergence_threshold=0.001,
        search_strategy=OptimizationStrategy.BAYESIAN,
        population_size=20,
        learning_rate=0.01,
    )


@pytest.fixture
def performance_hyperparameters() -> PerformanceHyperparameters:
    """Sample performance hyperparameters."""
    return PerformanceHyperparameters(
        batch_size=32,
        max_concurrent_requests=10,
        request_timeout=30.0,
        max_retries=3,
        cache_enabled=True,
    )


@pytest.fixture
def hyperparameter_config(
    model_hyperparameters: ModelHyperparameters,
    optimization_hyperparameters: OptimizationHyperparameters,
    performance_hyperparameters: PerformanceHyperparameters,
) -> HyperparameterConfig:
    """Sample hyperparameter configuration."""
    return HyperparameterConfig(
        model=model_hyperparameters,
        optimization=optimization_hyperparameters,
        performance=performance_hyperparameters,
        change_tracking_enabled=True,
    )


@pytest.fixture
def hyperparameter_constraint() -> HyperparameterConstraint:
    """Sample hyperparameter constraint."""
    return HyperparameterConstraint(
        parameter_name="temperature",
        parameter_type=HyperparameterType.FLOAT,
        min_value=0.0,
        max_value=2.0,
        step_size=0.1,
    )


# Provider fixtures
@pytest.fixture
def openai_config() -> OpenAIConfig:
    """Sample OpenAI provider configuration."""
    return OpenAIConfig(
        api_key=SecretStr("test-openai-key"),
        default_model="gpt-5-mini",
        max_retries=3,
        timeout=30.0,
        organization="test-org",
    )


@pytest.fixture
def anthropic_config() -> AnthropicConfig:
    """Sample Anthropic provider configuration."""
    return AnthropicConfig(
        api_key=SecretStr("test-anthropic-key"),
        default_model="claude-4-sonnet",
        max_tokens=4096,
        timeout=45.0,
    )


@pytest.fixture
def google_config() -> GoogleConfig:
    """Sample Google provider configuration."""
    return GoogleConfig(
        api_key=SecretStr("test-google-key"),
        default_model="gemini-2.5-flash",
        project_id="test-project",
        location="us-central1",
    )


@pytest.fixture
def custom_provider_config() -> CustomProviderConfig:
    """Sample custom provider configuration."""
    return CustomProviderConfig(
        provider_name="test-custom",
        api_key=SecretStr("test-custom-key"),
        base_url="https://api.example.com",
        endpoints={"completions": "/v1/completions"},
        request_format="openai",
    )


@pytest.fixture
def mock_provider_config() -> MockProviderConfig:
    """Sample mock provider configuration."""
    return MockProviderConfig(
        response_delay=0.1,
        error_rate=0.0,
        default_response="Mock response for testing",
        cost_per_input_token=0.0001,
        cost_per_output_token=0.0002,
    )


@pytest.fixture
def provider_registry(
    openai_config: OpenAIConfig,
    anthropic_config: AnthropicConfig,
    mock_provider_config: MockProviderConfig,
) -> ProviderRegistry:
    """Sample provider registry."""
    return ProviderRegistry(
        openai=openai_config,
        anthropic=anthropic_config,
        mock=mock_provider_config,
        default_provider=ProviderType.MOCK,
        fallback_providers=[ProviderType.OPENAI, ProviderType.ANTHROPIC],
    )


# Manager fixtures
@pytest.fixture
def config_manager(
    app_config: ApplicationConfig,
    hyperparameter_config: HyperparameterConfig,
    provider_registry: ProviderRegistry,
) -> ConfigurationManager:
    """Sample configuration manager."""
    return ConfigurationManager(
        app_config=app_config, hyperparameters=hyperparameter_config, providers=provider_registry
    )


# Loader fixtures
@pytest.fixture
def environment_loader() -> EnvironmentLoader:
    """Environment loader instance."""
    return EnvironmentLoader(prefix="LOGILLM_")


@pytest.fixture
def file_loader(yaml_config_file: Path) -> FileLoader:
    """File loader instance with YAML config."""
    return FileLoader(yaml_config_file)


@pytest.fixture
def profile_loader() -> ProfileLoader:
    """Profile loader instance."""
    return ProfileLoader(ConfigurationProfile.DEVELOPMENT)


@pytest.fixture
def multi_source_loader() -> MultiSourceLoader:
    """Multi-source loader instance."""
    return MultiSourceLoader()


# Test data generators
@pytest.fixture
def invalid_config_data() -> Dict[str, Any]:
    """Invalid configuration data for testing validation."""
    return {
        "debug": "not_a_boolean",
        "environment": "invalid_environment",
        "logging": {"level": "INVALID_LEVEL", "max_file_size_mb": -1},
        "hyperparameters": {
            "model": {
                "temperature": 5.0,  # Too high
                "max_tokens": -100,  # Negative
            }
        },
    }


@pytest.fixture
def edge_case_values() -> Dict[str, Any]:
    """Edge case values for testing boundaries."""
    return {
        "temperature": [0.0, 2.0, -0.1, 2.1],
        "max_tokens": [1, 128000, 0, 128001],
        "top_p": [0.0, 1.0, -0.1, 1.1],
        "batch_size": [1, 1000, 0, 1001],
        "timeout": [1.0, 300.0, 0.5, 300.1],
    }


# Markers for test organization
pytestmark = [pytest.mark.unit, pytest.mark.config]


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "unit: mark test as a unit test")
    config.addinivalue_line("markers", "config: mark test as configuration-related")
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "integration: mark test as integration test")
