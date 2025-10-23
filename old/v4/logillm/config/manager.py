"""
Thread-safe configuration management for LogiLLM v3.

This module provides centralized configuration management with thread safety,
runtime updates, validation, and change tracking for optimization workflows.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from .app import ApplicationConfig
from .base import ConfigurationChange, ValidationError
from .hyperparameters import HyperparameterConfig
from .providers import ProviderRegistry

T = TypeVar("T", bound=BaseModel)


class ConfigurationLock:
    """Thread-safe lock for configuration updates."""

    def __init__(self):
        self._lock = threading.RLock()
        self._readers = 0
        self._writers = 0
        self._write_ready = threading.Condition(self._lock)
        self._read_ready = threading.Condition(self._lock)

    @contextmanager
    def read_lock(self):
        """Context manager for read operations."""
        with self._lock:
            while self._writers > 0:
                self._read_ready.wait()
            self._readers += 1

        try:
            yield
        finally:
            with self._lock:
                self._readers -= 1
                if self._readers == 0:
                    self._write_ready.notify_all()

    @contextmanager
    def write_lock(self):
        """Context manager for write operations."""
        with self._lock:
            while self._writers > 0 or self._readers > 0:
                self._write_ready.wait()
            self._writers += 1

        try:
            yield
        finally:
            with self._lock:
                self._writers -= 1
                self._read_ready.notify_all()
                self._write_ready.notify_all()


class ConfigurationSnapshot(BaseModel):
    """
    Immutable snapshot of configuration state.

    Used for rollback functionality and change tracking.
    """

    timestamp: datetime
    snapshot_id: str
    app_config: ApplicationConfig
    hyperparameters: HyperparameterConfig
    providers: ProviderRegistry
    metadata: dict[str, Any]


class ConfigurationManager:
    """
    Thread-safe configuration manager for LogiLLM v3.

    Provides centralized management of all configuration aspects with
    thread safety, validation, change tracking, and rollback capabilities.
    """

    def __init__(
        self,
        app_config: ApplicationConfig | None = None,
        hyperparameters: HyperparameterConfig | None = None,
        providers: ProviderRegistry | None = None,
    ):
        """
        Initialize configuration manager.

        Args:
            app_config: Application configuration
            hyperparameters: Hyperparameter configuration
            providers: Provider registry
        """
        self._lock = ConfigurationLock()

        # Initialize configurations with defaults if not provided
        self._app_config = app_config or ApplicationConfig()
        self._hyperparameters = hyperparameters or HyperparameterConfig()
        self._providers = providers or ProviderRegistry()

        # Change tracking
        self._change_history: list[ConfigurationChange] = []
        self._max_history_length = 1000
        self._change_callbacks: list[Callable[[ConfigurationChange], None]] = []

        # Snapshots for rollback
        self._snapshots: dict[str, ConfigurationSnapshot] = {}
        self._max_snapshots = 10

        # Validation settings
        self._validation_enabled = True
        self._strict_validation = False

        # Create initial snapshot
        self._create_snapshot("initial")

    # Property accessors with read locks
    @property
    def app_config(self) -> ApplicationConfig:
        """Get application configuration (thread-safe read)."""
        with self._lock.read_lock():
            return self._app_config

    @property
    def hyperparameters(self) -> HyperparameterConfig:
        """Get hyperparameter configuration (thread-safe read)."""
        with self._lock.read_lock():
            return self._hyperparameters

    @property
    def providers(self) -> ProviderRegistry:
        """Get provider registry (thread-safe read)."""
        with self._lock.read_lock():
            return self._providers

    # Configuration update methods
    def update_app_config(self, **kwargs) -> None:
        """
        Update application configuration.

        Args:
            **kwargs: Configuration fields to update
        """
        with self._lock.write_lock():
            self._update_config(self._app_config, "app_config", **kwargs)

    def update_hyperparameters(self, **kwargs) -> None:
        """
        Update hyperparameter configuration.

        Args:
            **kwargs: Hyperparameter fields to update
        """
        with self._lock.write_lock():
            self._update_config(self._hyperparameters, "hyperparameters", **kwargs)

    def update_providers(self, **kwargs) -> None:
        """
        Update provider registry.

        Args:
            **kwargs: Provider fields to update
        """
        with self._lock.write_lock():
            self._update_config(self._providers, "providers", **kwargs)

    def _update_config(self, config: BaseModel, config_name: str, **kwargs) -> None:
        """
        Internal method to update configuration with validation and change tracking.

        Args:
            config: Configuration object to update
            config_name: Name of the configuration for tracking
            **kwargs: Fields to update
        """
        changes = []

        for field_name, new_value in kwargs.items():
            if hasattr(config, field_name):
                old_value = getattr(config, field_name)

                # Validate the change if validation is enabled
                if self._validation_enabled:
                    self._validate_field_change(config, field_name, new_value)

                # Apply the change
                try:
                    setattr(config, field_name, new_value)

                    # Record the change
                    change = ConfigurationChange(
                        field_path=f"{config_name}.{field_name}",
                        old_value=old_value,
                        new_value=new_value,
                        source="runtime",
                        change_id=f"{config_name}_{field_name}_{datetime.now(timezone.utc).isoformat()}",
                    )
                    changes.append(change)

                except (ValueError, PydanticValidationError) as e:
                    raise ValidationError(
                        f"Invalid value for {field_name}: {str(e)}",
                        field_path=f"{config_name}.{field_name}",
                        value=new_value,
                    )
            else:
                raise ValidationError(
                    f"Field '{field_name}' not found in {config_name} configuration",
                    field_path=f"{config_name}.{field_name}",
                )

        # Add changes to history
        self._change_history.extend(changes)
        self._trim_change_history()

        # Notify change callbacks
        for change in changes:
            self._notify_change_callbacks(change)

    def _validate_field_change(self, config: BaseModel, field_name: str, new_value: Any) -> None:
        """
        Validate a field change before applying it.

        Args:
            config: Configuration object
            field_name: Name of the field
            new_value: New value to validate

        Raises:
            ValidationError: If validation fails
        """
        # Get field info from the model
        field_info = config.__class__.model_fields.get(field_name)
        if not field_info:
            return

        # Basic type validation
        try:
            # Create a copy and try to set the value
            test_config = config.model_copy()
            setattr(test_config, field_name, new_value)

            # Validate the entire model to catch interdependencies
            if self._strict_validation:
                test_config.model_validate(test_config.model_dump())

        except (ValueError, PydanticValidationError) as e:
            raise ValidationError(f"Validation failed: {str(e)}")

    # Change tracking and callbacks
    def add_change_callback(self, callback: Callable[[ConfigurationChange], None]) -> None:
        """
        Add a callback to be notified of configuration changes.

        Args:
            callback: Function to call with ConfigurationChange objects
        """
        with self._lock.write_lock():
            if callback not in self._change_callbacks:
                self._change_callbacks.append(callback)

    def remove_change_callback(self, callback: Callable[[ConfigurationChange], None]) -> None:
        """
        Remove a change callback.

        Args:
            callback: Callback function to remove
        """
        with self._lock.write_lock():
            if callback in self._change_callbacks:
                self._change_callbacks.remove(callback)

    def _notify_change_callbacks(self, change: ConfigurationChange) -> None:
        """Notify all registered callbacks of a configuration change."""
        for callback in self._change_callbacks:
            try:
                callback(change)
            except Exception as e:
                # Log error but don't fail the configuration update
                print(f"Error in change callback: {e}")

    def _trim_change_history(self) -> None:
        """Trim change history to maximum length."""
        if len(self._change_history) > self._max_history_length:
            self._change_history = self._change_history[-self._max_history_length :]

    def get_change_history(self, limit: int | None = None) -> list[ConfigurationChange]:
        """
        Get configuration change history.

        Args:
            limit: Maximum number of changes to return

        Returns:
            List of configuration changes
        """
        with self._lock.read_lock():
            history = self._change_history.copy()
            if limit:
                history = history[-limit:]
            return history

    # Convenience getter for logging config
    def get_logging_config(self):
        return self._app_config.logging

    # Convenience: update config from a nested dictionary like {"logging": {"level": "DEBUG"}}
    def update_config(self, data: dict[str, Any]) -> None:
        """Update application configuration from a dictionary."""
        with self._lock.write_lock():
            # Top-level app fields
            for key in ["debug", "app_name", "app_version"]:
                if key in data:
                    setattr(self._app_config, key, data[key])

            # Nested logging
            if "logging" in data and isinstance(data["logging"], dict):
                for k, v in data["logging"].items():
                    if hasattr(self._app_config.logging, k):
                        setattr(self._app_config.logging, k, v)

            # Nested security
            if "security" in data and isinstance(data["security"], dict):
                for k, v in data["security"].items():
                    if hasattr(self._app_config.security, k):
                        setattr(self._app_config.security, k, v)

            # Nested performance
            if "performance" in data and isinstance(data["performance"], dict):
                for k, v in data["performance"].items():
                    if hasattr(self._app_config.performance, k):
                        setattr(self._app_config.performance, k, v)

            # Hyperparameters
            if "hyperparameters" in data and isinstance(data["hyperparameters"], dict):
                for group in ["model", "optimization", "performance"]:
                    if group in data["hyperparameters"] and hasattr(self._hyperparameters, group):
                        group_obj = getattr(self._hyperparameters, group)
                        for k, v in data["hyperparameters"][group].items():
                            if hasattr(group_obj, k):
                                setattr(group_obj, k, v)

    # Snapshot and rollback functionality
    def create_snapshot(self, snapshot_id: str, metadata: dict[str, Any] | None = None) -> None:
        """
        Create a configuration snapshot.

        Args:
            snapshot_id: Unique identifier for the snapshot
            metadata: Optional metadata to store with the snapshot
        """
        with self._lock.read_lock():
            self._create_snapshot(snapshot_id, metadata)

    def _create_snapshot(self, snapshot_id: str, metadata: dict[str, Any] | None = None) -> None:
        """Internal method to create snapshot (assumes lock is held)."""
        snapshot = ConfigurationSnapshot(
            timestamp=datetime.now(timezone.utc),
            snapshot_id=snapshot_id,
            app_config=self._app_config.model_copy(deep=True),
            hyperparameters=self._hyperparameters.model_copy(deep=True),
            providers=self._providers.model_copy(deep=True),
            metadata=metadata or {},
        )

        self._snapshots[snapshot_id] = snapshot

        # Trim snapshots if needed
        if len(self._snapshots) > self._max_snapshots:
            oldest_id = min(self._snapshots.keys(), key=lambda x: self._snapshots[x].timestamp)
            del self._snapshots[oldest_id]

    def rollback_to_snapshot(self, snapshot_id: str) -> None:
        """
        Rollback configuration to a previous snapshot.

        Args:
            snapshot_id: ID of the snapshot to rollback to

        Raises:
            KeyError: If snapshot ID not found
        """
        with self._lock.write_lock():
            if snapshot_id not in self._snapshots:
                raise KeyError(f"Snapshot '{snapshot_id}' not found")

            snapshot = self._snapshots[snapshot_id]

            # Record rollback as changes
            rollback_change = ConfigurationChange(
                field_path="system.rollback",
                old_value="current_state",
                new_value=snapshot_id,
                source="rollback",
                change_id=f"rollback_{snapshot_id}_{datetime.now(timezone.utc).isoformat()}",
            )
            self._change_history.append(rollback_change)

            # Restore configurations
            self._app_config = snapshot.app_config.model_copy(deep=True)
            self._hyperparameters = snapshot.hyperparameters.model_copy(deep=True)
            self._providers = snapshot.providers.model_copy(deep=True)

            # Notify callbacks
            self._notify_change_callbacks(rollback_change)

    def list_snapshots(self) -> list[str]:
        """
        List available snapshot IDs.

        Returns:
            List of snapshot IDs sorted by timestamp
        """
        with self._lock.read_lock():
            return sorted(self._snapshots.keys(), key=lambda x: self._snapshots[x].timestamp)

    # Utility methods
    def to_dict(self) -> dict[str, Any]:
        """
        Export all configurations as a dictionary.

        Returns:
            Dictionary containing all configuration data
        """
        with self._lock.read_lock():
            return {
                "app_config": self._app_config.model_dump(),
                "hyperparameters": self._hyperparameters.model_dump(),
                "providers": self._providers.model_dump(),
                "metadata": {
                    "change_history_length": len(self._change_history),
                    "snapshots_count": len(self._snapshots),
                    "last_modified": datetime.now(timezone.utc).isoformat(),
                },
            }

    def enable_validation(self, strict: bool = False) -> None:
        """
        Enable configuration validation.

        Args:
            strict: Enable strict validation mode
        """
        with self._lock.write_lock():
            self._validation_enabled = True
            self._strict_validation = strict

    def disable_validation(self) -> None:
        """Disable configuration validation."""
        with self._lock.write_lock():
            self._validation_enabled = False
            self._strict_validation = False

    def load_from_file(self, file_path: str | Path) -> None:
        """Load configuration from a JSON or YAML file and apply it."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(str(path))
        try:
            if path.suffix.lower() in (".yaml", ".yml"):
                import yaml  # type: ignore

                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            else:
                import json

                data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            raise ValidationError(f"Error loading configuration: {e}")

        if not isinstance(data, dict):
            raise ValidationError("Configuration file must contain a mapping at the top level")
        # Flatten round-trip saved structure if present
        if "app_config" in data and isinstance(data["app_config"], dict):
            merged: dict[str, Any] = {}
            merged.update(data["app_config"])
            if "hyperparameters" in data:
                merged["hyperparameters"] = data["hyperparameters"]
            if "providers" in data:
                merged["providers"] = data["providers"]
            data = merged

        self.update_config(data)


# Global configuration manager instance
_global_config_manager: ConfigurationManager | None = None
_config_lock = threading.Lock()


def get_config_manager() -> ConfigurationManager:
    """
    Get the global configuration manager instance.

    Returns:
        Global ConfigurationManager instance
    """
    global _global_config_manager

    if _global_config_manager is None:
        with _config_lock:
            if _global_config_manager is None:
                _global_config_manager = ConfigurationManager()

    # At this point, the global manager must be initialized
    assert _global_config_manager is not None
    return _global_config_manager


def set_config_manager(manager: ConfigurationManager) -> None:
    """
    Set the global configuration manager instance.

    Args:
        manager: ConfigurationManager instance to use globally
    """
    global _global_config_manager

    with _config_lock:
        _global_config_manager = manager


# Backwards-compatible alias
ConfigManager = ConfigurationManager
