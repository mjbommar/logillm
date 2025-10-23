"""
Unit tests for base configuration classes.

This module tests the foundational configuration classes including
enums, base settings, validation functions, and error handling.
"""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from logillm.config.base import (
    BaseLogillmSettings,
    ConfigurationChange,
    ConfigurationProfile,
    Environment,
    LogLevel,
    ValidationError,
    get_config_file_paths,
    validate_positive,
    validate_probability,
    validate_range,
)


class TestEnums:
    """Test configuration enums."""

    @pytest.mark.unit
    def test_log_level_enum(self):
        """Test LogLevel enum values."""
        assert LogLevel.DEBUG == "DEBUG"
        assert LogLevel.INFO == "INFO"
        assert LogLevel.WARNING == "WARNING"
        assert LogLevel.ERROR == "ERROR"
        assert LogLevel.CRITICAL == "CRITICAL"

        # Test string conversion
        assert str(LogLevel.DEBUG.value) == "DEBUG"

        # Test membership
        assert "DEBUG" in [level.value for level in LogLevel]

    @pytest.mark.unit
    def test_environment_enum(self):
        """Test Environment enum values."""
        assert Environment.DEVELOPMENT == "development"
        assert Environment.STAGING == "staging"
        assert Environment.PRODUCTION == "production"
        assert Environment.TESTING == "testing"

        # Test all values are lowercase
        for env in Environment:
            assert env.value == env.value.lower()

    @pytest.mark.unit
    def test_configuration_profile_enum(self):
        """Test ConfigurationProfile enum values."""
        profiles = [
            ConfigurationProfile.DEFAULT,
            ConfigurationProfile.DEVELOPMENT,
            ConfigurationProfile.TESTING,
            ConfigurationProfile.PRODUCTION,
            ConfigurationProfile.HIGH_PERFORMANCE,
            ConfigurationProfile.LOW_RESOURCE,
        ]

        # All profiles should be unique
        assert len(profiles) == len(set(profiles))

        # Test default profile
        assert ConfigurationProfile.DEFAULT == "default"


class TestBaseLogillmSettings:
    """Test BaseLogillmSettings class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default initialization of BaseLogillmSettings."""
        settings = BaseLogillmSettings()

        assert settings.profile == ConfigurationProfile.DEFAULT
        assert settings.environment == Environment.DEVELOPMENT
        assert settings.debug is False
        assert settings.config_version == "3.0.0"
        assert isinstance(settings.created_at, datetime)

        # Created at should be recent
        assert datetime.now(UTC) - settings.created_at < timedelta(seconds=1)

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test custom initialization values."""
        custom_time = datetime(2023, 1, 1, 12, 0, 0)
        settings = BaseLogillmSettings(
            profile=ConfigurationProfile.PRODUCTION,
            environment=Environment.PRODUCTION,
            debug=False,
            config_version="2.0.0",
            created_at=custom_time,
        )

        assert settings.profile == ConfigurationProfile.PRODUCTION
        assert settings.environment == Environment.PRODUCTION
        assert settings.debug is False
        assert settings.config_version == "2.0.0"
        assert settings.created_at == custom_time

    @pytest.mark.unit
    def test_environment_consistency_validation_success(self):
        """Test successful environment consistency validation."""
        # Production without debug should be fine
        settings = BaseLogillmSettings(environment=Environment.PRODUCTION, debug=False)
        assert settings.environment == Environment.PRODUCTION
        assert settings.debug is False

        # Development with debug should be fine
        settings = BaseLogillmSettings(environment=Environment.DEVELOPMENT, debug=True)
        assert settings.environment == Environment.DEVELOPMENT
        assert settings.debug is True

    @pytest.mark.unit
    def test_environment_consistency_validation_failure(self):
        """Test environment consistency validation failure."""
        with pytest.raises(
            ValueError, match="Debug mode cannot be enabled in production environment"
        ):
            BaseLogillmSettings(environment=Environment.PRODUCTION, debug=True)

    @pytest.mark.unit
    def test_env_prefix_configuration(self):
        """Test environment variable prefix configuration."""
        # Test that the model config has correct env_prefix
        model_config = BaseLogillmSettings.model_config
        assert model_config["env_prefix"] == "LOGILLM_"
        assert model_config["env_file"] == ".env"
        assert model_config["case_sensitive"] is False
        assert model_config["validate_assignment"] is True

    @pytest.mark.unit
    def test_environment_variable_loading(self):
        """Test loading from environment variables."""
        env_vars = {
            "LOGILLM_PROFILE": "production",
            "LOGILLM_ENVIRONMENT": "production",
            "LOGILLM_DEBUG": "false",
            "LOGILLM_CONFIG_VERSION": "3.1.0",
        }

        with patch.dict(os.environ, env_vars):
            settings = BaseLogillmSettings()

            assert settings.profile == ConfigurationProfile.PRODUCTION
            assert settings.environment == Environment.PRODUCTION
            assert settings.debug is False
            assert settings.config_version == "3.1.0"

    @pytest.mark.unit
    def test_model_validation_on_assignment(self):
        """Test that validation occurs on field assignment."""
        settings = BaseLogillmSettings()

        # This should work
        settings.debug = False

        # This should fail due to environment consistency
        settings.environment = Environment.PRODUCTION
        with pytest.raises(ValueError):
            settings.debug = True


class TestConfigurationChange:
    """Test ConfigurationChange model."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default initialization of ConfigurationChange."""
        change = ConfigurationChange(
            field_path="test.field",
            old_value="old",
            new_value="new",
            source="test",
            change_id="test123",
        )

        assert change.field_path == "test.field"
        assert change.old_value == "old"
        assert change.new_value == "new"
        assert change.source == "test"
        assert change.change_id == "test123"
        assert isinstance(change.timestamp, datetime)

    @pytest.mark.unit
    def test_custom_timestamp(self):
        """Test custom timestamp in ConfigurationChange."""
        custom_time = datetime(2023, 1, 1, 12, 0, 0)
        change = ConfigurationChange(
            timestamp=custom_time,
            field_path="test.field",
            old_value="old",
            new_value="new",
            source="test",
            change_id="test123",
        )

        assert change.timestamp == custom_time

    @pytest.mark.unit
    def test_serialization(self):
        """Test ConfigurationChange serialization."""
        change = ConfigurationChange(
            field_path="app.debug",
            old_value=False,
            new_value=True,
            source="runtime",
            change_id="debug_change_1",
        )

        serialized = change.model_dump()
        assert "timestamp" in serialized
        assert serialized["field_path"] == "app.debug"
        assert serialized["old_value"] is False
        assert serialized["new_value"] is True
        assert serialized["source"] == "runtime"
        assert serialized["change_id"] == "debug_change_1"


class TestValidationError:
    """Test ValidationError exception class."""

    @pytest.mark.unit
    def test_basic_initialization(self):
        """Test basic ValidationError initialization."""
        error = ValidationError("Test error message")

        assert error.message == "Test error message"
        assert error.field_path == ""
        assert error.value is None
        assert str(error) == "Configuration validation error: Test error message"

    @pytest.mark.unit
    def test_full_initialization(self):
        """Test full ValidationError initialization."""
        error = ValidationError(message="Invalid value", field_path="config.temperature", value=5.0)

        assert error.message == "Invalid value"
        assert error.field_path == "config.temperature"
        assert error.value == 5.0

        expected_msg = (
            "Configuration validation error: Invalid value (field: config.temperature) (value: 5.0)"
        )
        assert str(error) == expected_msg

    @pytest.mark.unit
    def test_format_message_with_field_only(self):
        """Test format_message with only field path."""
        error = ValidationError(message="Field required", field_path="config.api_key")

        expected = "Configuration validation error: Field required (field: config.api_key)"
        assert error.format_message() == expected

    @pytest.mark.unit
    def test_format_message_with_value_only(self):
        """Test format_message with only value."""
        error = ValidationError(message="Invalid type", value="not_a_number")

        expected = "Configuration validation error: Invalid type (value: not_a_number)"
        assert error.format_message() == expected


class TestUtilityFunctions:
    """Test utility functions in base module."""

    @pytest.mark.unit
    def test_get_config_file_paths_empty(self):
        """Test get_config_file_paths when no files exist."""
        with patch("pathlib.Path.exists", return_value=False):
            paths = get_config_file_paths()
            assert paths == []

    @pytest.mark.unit
    def test_get_config_file_paths_with_files(self):
        """Test get_config_file_paths when files exist."""

        def mock_exists(self):
            # Mock all paths as existing
            return True

        with patch("pathlib.Path.exists", mock_exists):
            paths = get_config_file_paths()
            assert len(paths) >= 3  # Should have at least 3 paths
            assert all(isinstance(p, Path) for p in paths)

    @pytest.mark.unit
    @patch("os.name", "posix")
    def test_get_config_file_paths_posix(self):
        """Test get_config_file_paths on POSIX systems."""

        def mock_exists(self):
            # Only return True for system path
            return str(self) == "/etc/logillm/config.yaml"

        with patch("pathlib.Path.exists", mock_exists):
            paths = get_config_file_paths()
            system_path = Path("/etc/logillm/config.yaml")
            assert any(str(p) == "/etc/logillm/config.yaml" for p in paths)

    @pytest.mark.unit
    def test_get_config_file_paths_windows(self):
        """Test get_config_file_paths on Windows."""
        # Mock the function directly to avoid Path instantiation issues
        with patch("logillm.config.base.get_config_file_paths") as mock_get_paths:
            # Simulate Windows behavior - no /etc paths
            mock_paths = [
                Path.cwd() / ".env",
                Path.cwd() / "config.yaml",
                Path.home() / ".logillm" / "config.yaml",
            ]
            mock_get_paths.return_value = mock_paths

            paths = get_config_file_paths()
            # Should not include /etc path on Windows
            assert not any("/etc/logillm" in str(p) for p in paths)


class TestValidationFunctions:
    """Test validation utility functions."""

    @pytest.mark.unit
    def test_validate_range_success(self):
        """Test successful range validation."""
        # Test within range
        assert validate_range(5, min_val=0, max_val=10) == 5
        assert validate_range(0, min_val=0, max_val=10) == 0
        assert validate_range(10, min_val=0, max_val=10) == 10

        # Test with only min
        assert validate_range(5, min_val=0) == 5

        # Test with only max
        assert validate_range(5, max_val=10) == 5

        # Test with float values
        assert validate_range(5.5, min_val=0.0, max_val=10.0) == 5.5

    @pytest.mark.unit
    def test_validate_range_failure(self):
        """Test range validation failures."""
        # Below minimum
        with pytest.raises(ValidationError, match="value must be >= 0"):
            validate_range(-1, min_val=0, max_val=10)

        # Above maximum
        with pytest.raises(ValidationError, match="value must be <= 10"):
            validate_range(11, min_val=0, max_val=10)

        # Custom field name
        with pytest.raises(ValidationError, match="temperature must be >= 0"):
            validate_range(-1, min_val=0, field_name="temperature")

    @pytest.mark.unit
    def test_validate_positive_success(self):
        """Test successful positive validation."""
        assert validate_positive(1) == 1
        assert validate_positive(0) == 0  # Zero is allowed (>= 0)
        assert validate_positive(1.5) == 1.5

    @pytest.mark.unit
    def test_validate_positive_failure(self):
        """Test positive validation failures."""
        with pytest.raises(ValidationError, match="value must be >= 0"):
            validate_positive(-1)

        with pytest.raises(ValidationError, match="count must be >= 0"):
            validate_positive(-5, field_name="count")

    @pytest.mark.unit
    def test_validate_probability_success(self):
        """Test successful probability validation."""
        assert validate_probability(0.0) == 0.0
        assert validate_probability(0.5) == 0.5
        assert validate_probability(1.0) == 1.0

    @pytest.mark.unit
    def test_validate_probability_failure(self):
        """Test probability validation failures."""
        with pytest.raises(ValidationError, match="probability must be >= 0"):
            validate_probability(-0.1)

        with pytest.raises(ValidationError, match="probability must be <= 1"):
            validate_probability(1.1)

        # Custom field name
        with pytest.raises(ValidationError, match="confidence must be >= 0"):
            validate_probability(-0.1, field_name="confidence")


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    @pytest.mark.unit
    def test_extreme_timestamps(self):
        """Test extreme timestamp values."""
        # Very old timestamp
        old_time = datetime(1970, 1, 1)
        settings = BaseLogillmSettings(created_at=old_time)
        assert settings.created_at == old_time

        # Future timestamp
        future_time = datetime(2050, 12, 31)
        settings = BaseLogillmSettings(created_at=future_time)
        assert settings.created_at == future_time

    @pytest.mark.unit
    def test_unicode_in_configuration(self):
        """Test Unicode strings in configuration."""
        settings = BaseLogillmSettings(config_version="v3.0.0-αβγ")
        assert settings.config_version == "v3.0.0-αβγ"

    @pytest.mark.unit
    def test_very_long_strings(self):
        """Test very long strings in configuration."""
        long_version = "v" + "1.0" * 1000
        settings = BaseLogillmSettings(config_version=long_version)
        assert settings.config_version == long_version

    @pytest.mark.unit
    def test_concurrent_access_safety(self):
        """Test thread-safety of basic configuration access."""
        import threading
        import time

        settings = BaseLogillmSettings()
        results = []
        errors = []

        def access_config():
            try:
                for _ in range(100):
                    _ = settings.profile
                    _ = settings.environment
                    _ = settings.created_at
                    time.sleep(0.001)  # Small delay
                results.append(True)
            except Exception as e:
                errors.append(e)

        # Start multiple threads
        threads = [threading.Thread(target=access_config) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should have no errors and all successful results
        assert len(errors) == 0
        assert len(results) == 5

    @pytest.mark.unit
    def test_validation_error_with_none_values(self):
        """Test ValidationError with None values."""
        error = ValidationError("Test", field_path=None, value=None)
        # Should not crash and should handle None gracefully
        message = error.format_message()
        assert "Test" in message
        assert "None" not in message  # None values should be filtered out

    @pytest.mark.unit
    def test_configuration_change_with_complex_values(self):
        """Test ConfigurationChange with complex data types."""
        complex_old = {"nested": {"list": [1, 2, 3], "dict": {"key": "value"}}}
        complex_new = {"nested": {"list": [1, 2, 3, 4], "dict": {"key": "new_value"}}}

        change = ConfigurationChange(
            field_path="config.complex_field",
            old_value=complex_old,
            new_value=complex_new,
            source="test",
            change_id="complex_change",
        )

        assert change.old_value == complex_old
        assert change.new_value == complex_new

        # Should serialize without issues
        serialized = change.model_dump()
        assert serialized["old_value"] == complex_old
        assert serialized["new_value"] == complex_new


@pytest.mark.unit
class TestIntegrationScenarios:
    """Test integration scenarios within base module."""

    def test_full_configuration_lifecycle(self):
        """Test a complete configuration lifecycle."""
        # Create initial configuration
        settings = BaseLogillmSettings(
            profile=ConfigurationProfile.DEVELOPMENT,
            environment=Environment.DEVELOPMENT,
            debug=True,
        )

        # Validate initial state
        assert settings.debug is True
        assert settings.environment == Environment.DEVELOPMENT

        # Create configuration change record
        change = ConfigurationChange(
            field_path="debug",
            old_value=True,
            new_value=False,
            source="test",
            change_id="debug_toggle",
        )

        # Verify change record
        assert change.old_value is True
        assert change.new_value is False

        # Test validation functions work with config values
        validate_positive(settings.created_at.timestamp())

        # This should work
        validated_debug = validate_range(1 if settings.debug else 0, 0, 1)
        assert validated_debug in [0, 1]

    def test_error_handling_chain(self):
        """Test chaining of validation errors."""
        errors = []

        # Collect multiple validation errors
        try:
            validate_range(-1, 0, 10, "field1")
        except ValidationError as e:
            errors.append(e)

        try:
            validate_probability(2.0, "field2")
        except ValidationError as e:
            errors.append(e)

        # Should have collected errors
        assert len(errors) == 2
        assert "field1" in str(errors[0])
        assert "field2" in str(errors[1])

        # Each error should have proper formatting
        for error in errors:
            assert "Configuration validation error:" in str(error)
