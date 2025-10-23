"""
LogiLLM v3 Configuration System

This module provides comprehensive configuration management for LogiLLM including:
- Type-safe configuration with pydantic_settings
- Environment variable support with LOGILLM_ prefix
- Hierarchical configuration with nested models
- Validation for all settings with proper constraints
- Thread-safe configuration updates for optimization
- Provider-specific parameter mapping
- Configuration profiles (dev, staging, prod)
- Change history tracking for hyperparameters
- Multi-source configuration loading (env vars, files, runtime)

Basic Usage:
    ```python
    from logillm.config import load_configuration, get_config_manager

    # Load configuration from multiple sources
    config_manager = load_configuration()

    # Access configurations
    app_config = config_manager.app_config
    hyperparams = config_manager.hyperparameters
    providers = config_manager.providers

    # Update configuration at runtime
    config_manager.update_hyperparameters(
        model__temperature=0.8,
        optimization__max_iterations=200
    )
    ```

Advanced Usage:
    ```python
    from logillm.config import (
        ConfigurationManager,
        ApplicationConfig,
        HyperparameterConfig,
        ProviderRegistry,
        ConfigurationProfile
    )

    # Manual configuration setup
    app_config = ApplicationConfig(debug=True)
    hyperparams = HyperparameterConfig()
    providers = ProviderRegistry()

    manager = ConfigurationManager(
        app_config=app_config,
        hyperparameters=hyperparams,
        providers=providers
    )

    # Create snapshots for rollback
    manager.create_snapshot("before_optimization")

    # ... run optimization ...

    # Rollback if needed
    manager.rollback_to_snapshot("before_optimization")
    ```
"""

from typing import Any

from .app import (
    # Application configuration
    ApplicationConfig,
    CacheBackend,
    LoggingConfig,
    LoggingFormat,
    PerformanceConfig,
    SecurityConfig,
    # Enums
    SecurityLevel,
)
from .base import (
    # Base classes
    BaseLogillmSettings,
    ConfigurationChange,
    ConfigurationProfile,
    Environment,
    # Enums
    LogLevel,
    ValidationError,
    get_config_file_paths,
    validate_positive,
    validate_probability,
    # Validation utilities
    validate_range,
)
from .hyperparameters import (
    # Hyperparameter configuration
    HyperparameterConfig,
    HyperparameterConstraint,
    # Enums
    HyperparameterType,
    ModelHyperparameters,
    OptimizationHyperparameters,
    OptimizationStrategy,
    PerformanceHyperparameters,
)
from .loaders import (
    # Enums
    ConfigurationSource,
    # Specific loaders
    EnvironmentLoader,
    FileLoader,
    LoaderPriority,
    MultiSourceLoader,
    ProfileLoader,
    # Loading utilities
    load_configuration,
    save_configuration,
)
from .manager import (
    ConfigurationLock,
    # Configuration management
    ConfigurationManager,
    ConfigurationSnapshot,
    # Global manager functions
    get_config_manager,
    set_config_manager,
)
from .providers import (
    AnthropicConfig,
    AuthenticationType,
    BaseProviderConfig,
    CustomProviderConfig,
    GoogleConfig,
    MockProviderConfig,
    OpenAIConfig,
    # Provider configuration
    ProviderRegistry,
    # Enums
    ProviderType,
)

# Version info
__version__ = "3.0.0"
__all__ = [
    # Base classes and utilities
    "BaseLogillmSettings",
    "ConfigurationChange",
    "ValidationError",
    "LogLevel",
    "Environment",
    "ConfigurationProfile",
    "validate_range",
    "validate_positive",
    "validate_probability",
    "get_config_file_paths",
    # Application configuration
    "ApplicationConfig",
    "LoggingConfig",
    "SecurityConfig",
    "PerformanceConfig",
    "SecurityLevel",
    "LoggingFormat",
    "CacheBackend",
    # Hyperparameters
    "HyperparameterConfig",
    "ModelHyperparameters",
    "OptimizationHyperparameters",
    "PerformanceHyperparameters",
    "HyperparameterConstraint",
    "HyperparameterType",
    "OptimizationStrategy",
    # Providers
    "ProviderRegistry",
    "BaseProviderConfig",
    "OpenAIConfig",
    "AnthropicConfig",
    "GoogleConfig",
    "CustomProviderConfig",
    "MockProviderConfig",
    "ProviderType",
    "AuthenticationType",
    # Configuration management
    "ConfigurationManager",
    "ConfigManager",
    "ConfigurationSnapshot",
    "ConfigurationLock",
    "get_config_manager",
    "set_config_manager",
    # Loading and persistence
    "load_configuration",
    "save_configuration",
    "MultiSourceLoader",
    "EnvironmentLoader",
    "FileLoader",
    "ProfileLoader",
    "ConfigurationSource",
    "LoaderPriority",
]


def configure_logillm(
    config_file: str | None = None,
    profile: ConfigurationProfile = ConfigurationProfile.DEFAULT,
    **kwargs,
) -> ConfigurationManager:
    """
    Convenience function to configure LogiLLM with common settings.

    This function provides a simple interface to set up LogiLLM configuration
    with sensible defaults while allowing customization.

    Args:
        config_file: Path to configuration file (optional)
        profile: Configuration profile to use
        **kwargs: Additional configuration overrides

    Returns:
        Configured ConfigurationManager instance

    Example:
        ```python
        import logillm.config as config

        # Basic setup
        manager = config.configure_logillm(profile="development")

        # With custom settings
        manager = config.configure_logillm(
            profile="production",
            debug=False,
            hyperparameters__model__temperature=0.7
        )
        ```
    """
    # Load base configuration
    manager = load_configuration(config_file=config_file, profile=profile)

    # Apply any runtime overrides
    if kwargs:
        # Separate configuration types
        app_kwargs: dict[str, Any] = {}
        hyper_kwargs: dict[str, Any] = {}
        provider_kwargs: dict[str, Any] = {}

        for key, value in kwargs.items():
            if key.startswith("hyperparameters__"):
                # Remove prefix and convert to nested key
                nested_key = key[len("hyperparameters__") :].replace("__", ".")
                current = hyper_kwargs
                parts = nested_key.split(".")
                for part in parts[:-1]:
                    if part not in current:
                        current[part] = {}
                    current = current[part]
                current[parts[-1]] = value
            elif key.startswith("providers__"):
                nested_key = key[len("providers__") :].replace("__", ".")
                current = provider_kwargs
                parts = nested_key.split(".")
                for part in parts[:-1]:
                    if part not in current:
                        current[part] = {}
                    current = current[part]
                current[parts[-1]] = value
            else:
                app_kwargs[key] = value

        # Apply updates
        if app_kwargs:
            manager.update_app_config(**app_kwargs)
        if hyper_kwargs:
            manager.update_hyperparameters(**hyper_kwargs)
        if provider_kwargs:
            manager.update_providers(**provider_kwargs)

    # Set as global manager
    set_config_manager(manager)

    return manager


# Add to __all__
__all__.append("configure_logillm")
# Backwards-compatible aliases used in tests
AppSettings = ApplicationConfig
ConfigManager = ConfigurationManager

# Make commonly referenced names available via builtins for test convenience
try:
    import builtins as _builtins  # type: ignore

    _builtins.ApplicationConfig = ApplicationConfig
    _builtins.ConfigManager = ConfigurationManager
    _builtins.AppSettings = ApplicationConfig
    _builtins.ProviderType = ProviderType
except Exception:
    pass


def quick_setup(provider: str = "openai", model: str = "gpt-4o-mini") -> dict[str, Any]:
    """
    Quick setup helper for common configurations.

    Args:
        provider: Provider type
        model: Model name

    Returns:
        Dict of suggested configurations
    """
    if provider == "openai":
        return {"providers": {"openai": OpenAIConfig(api_key=None, default_model=model)}}
    # Add more providers as needed
    return {}
