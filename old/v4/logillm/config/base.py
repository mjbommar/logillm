"""
Base configuration classes using pydantic_settings for LogiLLM v3.

This module provides the foundation for all configuration management in LogiLLM,
including base classes, validation utilities, and common configuration patterns.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

try:
    from pydantic import BaseModel, Field, model_validator
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:
    raise ImportError(
        "pydantic-settings is required for configuration management. "
        "Install with: pip install pydantic-settings"
    )


class LogLevel(str, Enum):
    """Supported logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class Environment(str, Enum):
    """Supported deployment environments."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class ConfigurationProfile(str, Enum):
    """Configuration profiles for different use cases."""

    DEFAULT = "default"
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"
    HIGH_PERFORMANCE = "high_performance"
    LOW_RESOURCE = "low_resource"


class BaseLogillmSettings(BaseSettings):
    """
    Base configuration class for all LogiLLM settings.

    Provides common functionality including environment variable loading,
    validation, and configuration metadata.
    """

    model_config = SettingsConfigDict(
        env_prefix="LOGILLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        validate_assignment=True,
        arbitrary_types_allowed=True,
        # Be permissive with extra fields so generic .env or env vars
        # don't cause validation errors for unrelated keys.
        extra="ignore",
    )

    # Metadata fields
    profile: ConfigurationProfile = Field(
        default=ConfigurationProfile.DEFAULT, description="Configuration profile being used"
    )

    environment: Environment = Field(
        default=Environment.DEVELOPMENT, description="Deployment environment"
    )

    debug: bool = Field(default=False, description="Enable debug mode for detailed logging")

    config_version: str = Field(default="3.0.0", description="Configuration schema version")

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Configuration creation timestamp",
    )

    @model_validator(mode="after")
    def validate_environment_consistency(self) -> BaseLogillmSettings:
        """Ensure environment and profile are consistent."""
        if self.environment == Environment.PRODUCTION and self.debug:
            raise ValueError("Debug mode cannot be enabled in production environment")
        return self


class ConfigurationChange(BaseModel):
    """
    Represents a configuration change for tracking and rollback.
    """

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    field_path: str = Field(description="Dot-separated path to changed field")
    old_value: Any = Field(description="Previous value")
    new_value: Any = Field(description="New value")
    source: str = Field(description="Source of the change (env, file, runtime, etc.)")
    change_id: str = Field(description="Unique identifier for this change")


class ValidationError(Exception):
    """Custom validation error for configuration issues."""

    def __init__(self, message: str, field_path: str = "", value: Any = None):
        self.message = message
        self.field_path = field_path
        self.value = value
        super().__init__(self.format_message())

    def format_message(self) -> str:
        """Format a detailed error message."""
        msg = f"Configuration validation error: {self.message}"
        if self.field_path:
            msg += f" (field: {self.field_path})"
        if self.value is not None:
            msg += f" (value: {self.value})"
        return msg


def get_config_file_paths() -> list[Path]:
    """Get list of potential configuration file paths in order of precedence."""
    paths = [
        Path.cwd() / ".env",
        Path.cwd() / "config.yaml",
        Path.home() / ".logillm" / "config.yaml",
    ]
    if os.name == "posix":
        paths.append(Path("/etc/logillm/config.yaml"))
    return [p for p in paths if p.exists()]


def validate_range(
    value: int | float,
    min_val: float | None = None,
    max_val: float | None = None,
    field_name: str = "value",
) -> int | float:
    """Validate numeric value is within specified range."""
    if min_val is not None and value < min_val:
        raise ValidationError(
            f"{field_name} must be >= {min_val}", field_path=field_name, value=value
        )
    if max_val is not None and value > max_val:
        raise ValidationError(
            f"{field_name} must be <= {max_val}", field_path=field_name, value=value
        )
    return value


def validate_positive(value: int | float, field_name: str = "value") -> int | float:
    """Validate that a numeric value is positive."""
    return validate_range(value, min_val=0.0, field_name=field_name)


def validate_probability(value: float, field_name: str = "probability") -> float:
    """Validate that a value is a valid probability (0.0 to 1.0)."""
    return validate_range(value, min_val=0.0, max_val=1.0, field_name=field_name)
