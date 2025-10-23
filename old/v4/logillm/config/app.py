"""
Application-level configuration settings for LogiLLM v3.

This module provides configuration for application behavior, logging,
security, and runtime features.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from .base import BaseLogillmSettings, Environment, LogLevel


class SecurityLevel(str, Enum):
    """Security levels for API access and data handling."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    ENTERPRISE = "enterprise"


class LoggingFormat(str, Enum):
    """Supported logging output formats."""

    TEXT = "text"
    JSON = "json"
    STRUCTURED = "structured"


class CacheBackend(str, Enum):
    """Supported cache backends."""

    MEMORY = "memory"
    REDIS = "redis"
    DISK = "disk"
    DISABLED = "disabled"


class LoggingConfig(BaseLogillmSettings):
    """Logging configuration settings."""

    # Allow unrelated keys from a generic .env file without failing validation.
    # We still honor the `LOGILLM_` prefix for our own fields.
    model_config = SettingsConfigDict(
        env_prefix="LOGILLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        validate_assignment=True,
        arbitrary_types_allowed=True,
        extra="ignore",
    )

    # Basic logging settings
    level: LogLevel = Field(default=LogLevel.INFO, description="Minimum logging level")

    format: LoggingFormat = Field(default=LoggingFormat.TEXT, description="Log output format")

    # Output destinations
    console_enabled: bool = Field(default=True, description="Enable console logging")

    file_enabled: bool = Field(default=True, description="Enable file logging")

    file_path: Path | None = Field(
        default=None, description="Path to log file (auto-generated if None)"
    )

    # Log management
    max_file_size_mb: int = Field(
        default=100, description="Maximum log file size in MB", ge=1, le=1000
    )

    backup_count: int = Field(
        default=5, description="Number of backup log files to keep", ge=0, le=100
    )

    # Performance logging
    track_performance: bool = Field(default=True, description="Track and log performance metrics")

    slow_request_threshold_seconds: float = Field(
        default=5.0, description="Threshold for logging slow requests", ge=0.1, le=300.0
    )

    # Sensitive data handling
    mask_sensitive_data: bool = Field(default=True, description="Mask sensitive data in logs")

    sensitive_fields: set[str] = Field(
        default_factory=lambda: {
            "api_key",
            "password",
            "token",
            "secret",
            "email",
            "ssn",
            "credit_card",
            "phone",
        },
        description="Fields to mask in logs",
    )

    # Additional optional fields commonly used in integration tests/configs
    show_thread: bool = Field(default=False, description="Show thread info in logs")
    show_process: bool = Field(default=False, description="Show process info in logs")
    enable_performance: bool = Field(default=True, description="Enable performance features")
    performance_sample_rate: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Sample rate for performance logging"
    )
    file_rotation: str | None = Field(default=None, description="File rotation strategy")
    max_bytes: int | None = Field(
        default=None, description="Max bytes for rotation (overrides size in MB if set)"
    )
    handlers: list[str] = Field(
        default_factory=list, description="Enabled handler types (console, file, jsonl)"
    )
    jsonl_path: Path | None = Field(default=None, description="Path for JSONL logs")
    enable_callbacks: bool = Field(default=True, description="Enable callback system")
    mask_pii: bool | None = Field(default=None, description="Alias for mask_sensitive_data")


class SecurityConfig(BaseLogillmSettings):
    """Security configuration settings."""

    security_level: SecurityLevel = Field(
        default=SecurityLevel.MEDIUM, description="Overall security level"
    )

    # API security
    require_api_key: bool = Field(default=True, description="Require API key for requests")

    api_key_rotation_days: int = Field(
        default=90, description="Days between required API key rotation", ge=1, le=365
    )

    # Rate limiting
    rate_limit_enabled: bool = Field(default=True, description="Enable rate limiting")

    requests_per_minute: int = Field(
        default=100, description="Maximum requests per minute per client", ge=1, le=10000
    )

    requests_per_hour: int = Field(
        default=1000, description="Maximum requests per hour per client", ge=1, le=100000
    )

    # Data handling
    encrypt_config_files: bool = Field(
        default=False, description="Encrypt configuration files at rest"
    )

    audit_logging_enabled: bool = Field(default=True, description="Enable security audit logging")

    allowed_hosts: list[str] = Field(
        default_factory=list, description="List of allowed host patterns"
    )


class PerformanceConfig(BaseLogillmSettings):
    """Performance and resource management configuration."""

    # Memory management
    max_memory_mb: int | None = Field(
        default=None, description="Maximum memory usage in MB", ge=100
    )

    memory_cleanup_threshold: float = Field(
        default=0.8, description="Memory usage threshold for cleanup", ge=0.1, le=0.95
    )

    # Caching
    cache_backend: CacheBackend = Field(
        default=CacheBackend.MEMORY, description="Cache backend to use"
    )

    cache_max_size_mb: int = Field(
        default=256, description="Maximum cache size in MB", ge=1, le=10000
    )

    cache_ttl_seconds: int = Field(
        default=3600, description="Default cache time-to-live in seconds", ge=60, le=86400
    )

    # Connection pooling
    connection_pool_size: int = Field(
        default=10, description="Size of connection pool", ge=1, le=100
    )

    connection_timeout_seconds: float = Field(
        default=30.0, description="Connection timeout in seconds", ge=1.0, le=300.0
    )

    # Background tasks
    background_tasks_enabled: bool = Field(
        default=True, description="Enable background task processing"
    )

    max_background_workers: int = Field(
        default=4, description="Maximum number of background workers", ge=1, le=50
    )


class ApplicationConfig(BaseLogillmSettings):
    """
    Main application configuration combining all subsystems.

    This is the primary configuration class that applications
    should use to access all settings.
    """

    # Application metadata
    app_name: str = Field(default="LogiLLM", description="Application name")

    app_version: str = Field(default="3.0.0", description="Application version")

    # Component configurations
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig, description="Logging configuration"
    )

    security: SecurityConfig = Field(
        default_factory=SecurityConfig, description="Security configuration"
    )

    performance: PerformanceConfig = Field(
        default_factory=PerformanceConfig, description="Performance configuration"
    )

    # Runtime settings
    startup_checks_enabled: bool = Field(default=True, description="Enable startup health checks")

    graceful_shutdown_timeout: float = Field(
        default=30.0, description="Graceful shutdown timeout in seconds", ge=1.0, le=300.0
    )

    # Feature flags
    features: dict[str, bool] = Field(
        default_factory=dict, description="Feature flags for experimental functionality"
    )

    # Development settings
    hot_reload_enabled: bool = Field(default=False, description="Enable hot reload in development")

    debug_endpoints_enabled: bool = Field(default=False, description="Enable debug endpoints")

    @field_validator("debug_endpoints_enabled", "hot_reload_enabled")
    @classmethod
    def validate_debug_settings(cls, v: bool, info) -> bool:
        """Ensure debug settings are only enabled in development."""
        # Access the environment from the model context if available
        if hasattr(info.data, "environment"):
            env = info.data.get("environment", Environment.DEVELOPMENT)
            if v and env == Environment.PRODUCTION:
                raise ValueError("Debug settings cannot be enabled in production")
        return v

    def get_log_file_path(self) -> Path:
        """
        Get the path for log files, creating directories if needed.

        Returns:
            Path to the log file
        """
        if self.logging.file_path:
            log_path = self.logging.file_path
        else:
            # Default log path
            if self.environment == Environment.PRODUCTION:
                log_dir = Path("/var/log/logillm")
            else:
                log_dir = Path.cwd() / "logs"

            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{self.app_name.lower()}.log"

        return log_path

    def is_feature_enabled(self, feature_name: str) -> bool:
        """
        Check if a feature flag is enabled.

        Args:
            feature_name: Name of the feature to check

        Returns:
            True if the feature is enabled, False otherwise
        """
        return self.features.get(feature_name, False)

    def enable_feature(self, feature_name: str) -> None:
        """Enable a feature flag."""
        self.features[feature_name] = True

    def disable_feature(self, feature_name: str) -> None:
        """Disable a feature flag."""
        self.features[feature_name] = False
