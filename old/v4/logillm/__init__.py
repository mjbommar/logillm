"""
LogiLLM: A generic, high-performance, low-dependency LLM programming framework.

Inspired by DSPy but designed for fewer dependencies, cleaner abstractions, and less jargon.

Core Architecture:
    Application Layer (User Programs)
        |
    Module Layer (Execution Strategies)
        |
    Signature Layer (I/O Specifications)
        |
    Adapter Layer (Format Conversion)
        |
    Provider Layer (LM Communication)
        |
    Core Layer (Base Abstractions)
"""

from typing import Union

__version__ = "0.3.0"

# version tuple
__version_info__ = (0, 3, 0)

# Import exceptions for easy access
# Import configuration system
from logillm.config import (  # isort: skip
    ApplicationConfig,
    ConfigurationManager,
    Environment,
    HyperparameterConfig,
    LoggingConfig,
    LoggingFormat,
    LogLevel,
)
from logillm.core.predict import Predict  # isort: skip
from logillm.core.signatures.base import Signature  # isort: skip
from logillm.core.signatures.fields import Input, Output  # isort: skip
from logillm.exceptions import (  # isort: skip
    LogiLLMError,
    LogiLLMRuntimeError,
    ModelHTTPError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
    UsageLimitExceeded,
    UserError,
)
from logillm.logging import (  # isort: skip
    configure_logging,
    get_logger,
    log_llm_request,
    log_llm_response,
    logging_context,
    track_module,
    track_performance,
)
from logillm.core.serialization import (  # isort: skip
    save_program,
    load_program,
)
from . import llm as llm  # discoverable llm.<fn> helpers
from .llm import (
    agent,
    classify,
    configure,
    explain_last,
    extract,
    image_caption,
    parallel,
    struct,
    text,
    with_default,
)


# Initialize default configuration and logging
def initialize(
    config_file: Union[str, None] = None,
    log_level: Union[str, None] = None,
    environment: Union[str, None] = None,
) -> ConfigurationManager:
    """
    Initialize LogiLLM with configuration and logging.

    Args:
        config_file: Optional path to configuration file
        log_level: Optional log level override
        environment: Optional environment (development, staging, production)

    Returns:
        ConfigurationManager: The initialized configuration manager
    """
    from pathlib import Path

    # Create config manager
    manager = ConfigurationManager()

    # Load from file if provided
    if config_file:
        from logillm.config import load_configuration

        manager = load_configuration(config_file=str(config_file))

    # Override with parameters using manager update methods for validation
    if log_level:
        manager.update_config({"logging": {"level": LogLevel(log_level)}})
    if environment:
        manager.update_config({"environment": Environment(environment)})

    # Configure logging based on settings
    logging_config = manager.app_config.logging
    configure_logging(logging_config)

    # Log initialization
    logger = get_logger(__name__)
    logger.info(
        "LogiLLM initialized",
        version=__version__,
        environment=manager.app_config.environment.value,
        log_level=logging_config.level.value,
    )

    return manager


# Export all public APIs
__all__ = [
    # Version
    "__version__",
    "__version_info__",
    # Initialization
    "initialize",
    # Exceptions
    "LogiLLMError",
    "UserError",
    "LogiLLMRuntimeError",
    "ProviderError",
    "ModelHTTPError",
    "RateLimitError",
    "QuotaExceededError",
    "UsageLimitExceeded",
    # Configuration
    "ConfigurationManager",
    "ApplicationConfig",
    "HyperparameterConfig",
    "LoggingConfig",
    "Environment",
    "LogLevel",
    "LoggingFormat",
    # Logging
    "configure_logging",
    "get_logger",
    "logging_context",
    "track_module",
    "track_performance",
    "log_llm_request",
    "log_llm_response",
    # Intuitive, top-level primitives
    "Predict",
    "Signature",
    "Input",
    "Output",
    # Program persistence
    "save_program",
    "load_program",
    # Starter API (ergonomic)
    "llm",
    "text",
    "struct",
    "extract",
    "classify",
    "agent",
    "parallel",
    "explain_last",
    "image_caption",
    "configure",
    "with_default",
]
