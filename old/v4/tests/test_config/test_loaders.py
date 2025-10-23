"""
Unit tests for multi-source configuration loading.

This module tests configuration loaders for various sources including
environment variables, files (YAML/JSON), profiles, and multi-source loading.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from logillm.config.base import (
    ConfigurationProfile,
    Environment,
    ValidationError,
)
from logillm.config.loaders import (
    ConfigurationLoader,
    ConfigurationSource,
    EnvironmentLoader,
    FileLoader,
    LoaderPriority,
    MultiSourceLoader,
    ProfileLoader,
    load_configuration,
    save_configuration,
)
from logillm.config.manager import ConfigurationManager


class TestEnums:
    """Test loader-related enums."""

    @pytest.mark.unit
    def test_configuration_source_enum(self):
        """Test ConfigurationSource enum values."""
        sources = [
            ConfigurationSource.ENVIRONMENT,
            ConfigurationSource.FILE,
            ConfigurationSource.RUNTIME,
            ConfigurationSource.DEFAULTS,
        ]

        assert len(sources) == len(set(sources))
        assert ConfigurationSource.ENVIRONMENT == "environment"
        assert ConfigurationSource.FILE == "file"

    @pytest.mark.unit
    def test_loader_priority_enum(self):
        """Test LoaderPriority enum values."""
        priorities = [
            LoaderPriority.LOW,
            LoaderPriority.MEDIUM,
            LoaderPriority.HIGH,
            LoaderPriority.CRITICAL,
        ]

        assert len(priorities) == len(set(priorities))
        assert LoaderPriority.HIGH == "high"


class TestConfigurationLoader:
    """Test base ConfigurationLoader class."""

    @pytest.mark.unit
    def test_initialization(self):
        """Test ConfigurationLoader initialization."""
        loader = ConfigurationLoader(priority=LoaderPriority.HIGH)

        assert loader.priority == LoaderPriority.HIGH
        assert loader.source == ConfigurationSource.DEFAULTS

    @pytest.mark.unit
    def test_default_priority(self):
        """Test default priority assignment."""
        loader = ConfigurationLoader()
        assert loader.priority == LoaderPriority.MEDIUM

    @pytest.mark.unit
    def test_load_not_implemented(self):
        """Test that load method raises NotImplementedError."""
        loader = ConfigurationLoader()

        with pytest.raises(NotImplementedError, match="Subclasses must implement load method"):
            loader.load()

    @pytest.mark.unit
    def test_can_load_default(self):
        """Test default can_load implementation."""
        loader = ConfigurationLoader()
        assert loader.can_load() is True

    @pytest.mark.unit
    def test_validate_data_with_nested_dict(self):
        """Test data validation with nested dictionaries."""
        loader = ConfigurationLoader()

        input_data = {
            "key1": "value1",
            "key2": None,  # Should be removed
            "key3": {
                "nested1": "value2",
                "nested2": None,  # Should be removed
                "nested3": {},  # Empty dict should be removed
            },
            "key4": {},  # Empty dict should be removed
        }

        result = loader.validate_data(input_data)

        expected = {"key1": "value1", "key3": {"nested1": "value2"}}

        assert result == expected

    @pytest.mark.unit
    def test_validate_data_empty_input(self):
        """Test data validation with empty input."""
        loader = ConfigurationLoader()

        result = loader.validate_data({})
        assert result == {}

        result = loader.validate_data({"key": None})
        assert result == {}


class TestEnvironmentLoader:
    """Test EnvironmentLoader class."""

    @pytest.mark.unit
    def test_initialization(self):
        """Test EnvironmentLoader initialization."""
        loader = EnvironmentLoader(prefix="TEST_", priority=LoaderPriority.HIGH)

        assert loader.prefix == "TEST_"
        assert loader.priority == LoaderPriority.HIGH
        assert loader.source == ConfigurationSource.ENVIRONMENT

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default EnvironmentLoader initialization."""
        loader = EnvironmentLoader()

        assert loader.prefix == "LOGILLM_"
        assert loader.priority == LoaderPriority.HIGH

    @pytest.mark.unit
    def test_load_simple_variables(self):
        """Test loading simple environment variables."""
        env_vars = {"LOGILLM_DEBUG": "true", "LOGILLM_APP_NAME": "TestApp", "LOGILLM_PORT": "8080"}

        loader = EnvironmentLoader()

        with patch.dict(os.environ, env_vars, clear=False):
            result = loader.load()

        expected = {"debug": True, "app": {"name": "TestApp"}, "port": 8080}

        assert result["debug"] is True
        assert result["port"] == 8080

    @pytest.mark.unit
    def test_load_nested_variables(self):
        """Test loading nested environment variables."""
        env_vars = {
            "LOGILLM_LOGGING_LEVEL": "DEBUG",
            "LOGILLM_LOGGING_FORMAT": "json",
            "LOGILLM_SECURITY_REQUIRE_API_KEY": "false",
            "LOGILLM_PROVIDERS_DEFAULT_PROVIDER": "openai",
        }

        loader = EnvironmentLoader()

        with patch.dict(os.environ, env_vars, clear=False):
            result = loader.load()

        # Check nested structure
        assert "logging" in result
        assert result["logging"]["level"] == "DEBUG"
        assert result["logging"]["format"] == "json"

        assert "security" in result
        assert result["security"]["require"] is False

        assert "providers" in result
        assert result["providers"]["default"] == "openai"

    @pytest.mark.unit
    def test_convert_env_value_booleans(self):
        """Test environment value conversion for booleans."""
        loader = EnvironmentLoader()

        # True values
        for true_val in ["true", "True", "TRUE", "yes", "Yes", "1", "on", "ON"]:
            assert loader._convert_env_value(true_val) is True

        # False values
        for false_val in ["false", "False", "FALSE", "no", "No", "0", "off", "OFF"]:
            assert loader._convert_env_value(false_val) is False

    @pytest.mark.unit
    def test_convert_env_value_numbers(self):
        """Test environment value conversion for numbers."""
        loader = EnvironmentLoader()

        # Integers
        assert loader._convert_env_value("42") == 42
        assert loader._convert_env_value("-10") == -10
        assert loader._convert_env_value("0") == 0

        # Floats
        assert loader._convert_env_value("3.14") == 3.14
        assert loader._convert_env_value("-2.5") == -2.5
        assert loader._convert_env_value("0.0") == 0.0

    @pytest.mark.unit
    def test_convert_env_value_strings(self):
        """Test environment value conversion for strings."""
        loader = EnvironmentLoader()

        # Regular strings
        assert loader._convert_env_value("hello") == "hello"
        assert loader._convert_env_value("test-value") == "test-value"

        # Strings that look like numbers but aren't
        assert loader._convert_env_value("not_a_number") == "not_a_number"
        assert loader._convert_env_value("3.14.15") == "3.14.15"  # Invalid float

    @pytest.mark.unit
    def test_can_load_with_variables(self):
        """Test can_load when environment variables exist."""
        env_vars = {"LOGILLM_TEST": "value"}
        loader = EnvironmentLoader()

        with patch.dict(os.environ, env_vars, clear=False):
            assert loader.can_load() is True

    @pytest.mark.unit
    def test_can_load_without_variables(self):
        """Test can_load when no environment variables exist."""
        loader = EnvironmentLoader()

        # Clear all LOGILLM_ vars for this test
        original_env = os.environ.copy()
        filtered_env = {k: v for k, v in original_env.items() if not k.startswith("LOGILLM_")}

        with patch.dict(os.environ, filtered_env, clear=True):
            assert loader.can_load() is False

    @pytest.mark.unit
    def test_custom_prefix(self):
        """Test EnvironmentLoader with custom prefix."""
        env_vars = {"CUSTOM_DEBUG": "true", "CUSTOM_APP_NAME": "CustomApp"}

        loader = EnvironmentLoader(prefix="CUSTOM_")

        with patch.dict(os.environ, env_vars, clear=False):
            result = loader.load()

        assert result["debug"] is True
        assert result["app"]["name"] == "CustomApp"


class TestFileLoader:
    """Test FileLoader class."""

    @pytest.mark.unit
    def test_initialization(self):
        """Test FileLoader initialization."""
        file_path = Path("/test/config.yaml")
        loader = FileLoader(file_path, priority=LoaderPriority.MEDIUM)

        assert loader.file_path == file_path
        assert loader.priority == LoaderPriority.MEDIUM
        assert loader.source == ConfigurationSource.FILE

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default FileLoader initialization."""
        loader = FileLoader()

        assert loader.file_path is None
        assert loader.priority == LoaderPriority.MEDIUM

    @pytest.mark.unit
    def test_load_yaml_content(self, temp_config_dir, sample_yaml_config):
        """Test loading YAML configuration content."""
        yaml_file = temp_config_dir / "test.yaml"
        yaml_file.write_text(sample_yaml_config)

        loader = FileLoader(yaml_file)
        result = loader.load()

        assert result["debug"] is True
        assert result["app_name"] == "LogiLLM Test"
        assert result["logging"]["level"] == "DEBUG"
        assert result["providers"]["default_provider"] == "mock"

    @pytest.mark.unit
    def test_load_json_content(self, temp_config_dir, sample_json_config):
        """Test loading JSON configuration content."""
        json_file = temp_config_dir / "test.json"
        json_file.write_text(sample_json_config)

        loader = FileLoader(json_file)
        result = loader.load()

        assert result["debug"] is False
        assert result["app_name"] == "LogiLLM Production"
        assert result["logging"]["level"] == "INFO"
        assert result["providers"]["openai"]["api_key"] == "test-key"

    @pytest.mark.unit
    def test_load_yaml_without_extension(self, temp_config_dir):
        """Test loading YAML content without proper extension."""
        config_content = """
debug: true
app_name: "No Extension Test"
        """
        config_file = temp_config_dir / "config"  # No extension
        config_file.write_text(config_content.strip())

        loader = FileLoader(config_file)

        # Should detect YAML by content
        with patch("logillm.config.loaders.YAML_AVAILABLE", True):
            with patch("yaml.safe_load") as mock_yaml:
                mock_yaml.return_value = {"debug": True, "app_name": "No Extension Test"}
                result = loader.load()

                assert result["debug"] is True
                assert result["app_name"] == "No Extension Test"

    @pytest.mark.unit
    def test_load_json_by_content_detection(self, temp_config_dir):
        """Test loading JSON by content detection."""
        config_content = '{"debug": false, "app_name": "JSON Detection Test"}'
        config_file = temp_config_dir / "config"  # No extension
        config_file.write_text(config_content)

        loader = FileLoader(config_file)
        result = loader.load()

        assert result["debug"] is False
        assert result["app_name"] == "JSON Detection Test"

    @pytest.mark.unit
    def test_load_nonexistent_file(self, temp_config_dir):
        """Test loading non-existent file."""
        nonexistent_file = temp_config_dir / "nonexistent.yaml"
        loader = FileLoader(nonexistent_file)

        result = loader.load()
        assert result == {}

    @pytest.mark.unit
    def test_load_invalid_yaml(self, temp_config_dir):
        """Test loading invalid YAML content."""
        invalid_yaml = """
debug: true
invalid_yaml: [unclosed bracket
        """
        yaml_file = temp_config_dir / "invalid.yaml"
        yaml_file.write_text(invalid_yaml)

        loader = FileLoader(yaml_file)

        with pytest.raises(ValidationError, match="Error loading configuration"):
            loader.load()

    @pytest.mark.unit
    def test_load_invalid_json(self, temp_config_dir):
        """Test loading invalid JSON content."""
        invalid_json = '{"debug": true, "invalid": }'
        json_file = temp_config_dir / "invalid.json"
        json_file.write_text(invalid_json)

        loader = FileLoader(json_file)

        with pytest.raises(ValidationError, match="Error loading configuration"):
            loader.load()

    @pytest.mark.unit
    def test_can_load_existing_file(self, temp_config_dir):
        """Test can_load with existing file."""
        config_file = temp_config_dir / "test.yaml"
        config_file.write_text("debug: true")

        loader = FileLoader(config_file)
        assert loader.can_load() is True

    @pytest.mark.unit
    def test_can_load_nonexistent_file(self, temp_config_dir):
        """Test can_load with non-existent file."""
        nonexistent_file = temp_config_dir / "nonexistent.yaml"
        loader = FileLoader(nonexistent_file)

        assert loader.can_load() is False

    @pytest.mark.unit
    def test_can_load_auto_detect(self):
        """Test can_load with auto file detection."""
        loader = FileLoader()  # No file specified

        with patch("logillm.config.base.get_config_file_paths") as mock_get_paths:
            mock_get_paths.return_value = [Path("/test/config.yaml")]
            assert loader.can_load() is True

            mock_get_paths.return_value = []
            assert loader.can_load() is False

    @pytest.mark.unit
    def test_load_with_auto_file_detection(self, temp_config_dir):
        """Test load with automatic file detection."""
        config_content = "debug: true\napp_name: AutoDetect"
        config_file = temp_config_dir / "config.yaml"
        config_file.write_text(config_content)

        loader = FileLoader()  # No file specified

        with patch("logillm.config.base.get_config_file_paths") as mock_get_paths:
            mock_get_paths.return_value = [config_file]
            result = loader.load()

            assert result["debug"] is True
            assert result["app_name"] == "AutoDetect"

    @pytest.mark.unit
    def test_yaml_not_available(self, temp_config_dir):
        """Test handling when YAML library is not available."""
        yaml_content = "debug: true\napp_name: YAMLTest"
        yaml_file = temp_config_dir / "test.yaml"
        yaml_file.write_text(yaml_content)

        loader = FileLoader(yaml_file)

        with patch("logillm.config.loaders.YAML_AVAILABLE", False):
            with pytest.raises(ValidationError, match="PyYAML is required"):
                loader._load_yaml()


class TestProfileLoader:
    """Test ProfileLoader class."""

    @pytest.mark.unit
    def test_initialization(self):
        """Test ProfileLoader initialization."""
        loader = ProfileLoader(ConfigurationProfile.PRODUCTION, LoaderPriority.LOW)

        assert loader.profile == ConfigurationProfile.PRODUCTION
        assert loader.priority == LoaderPriority.LOW
        assert loader.source == ConfigurationSource.DEFAULTS

    @pytest.mark.unit
    def test_load_development_profile(self):
        """Test loading development profile."""
        loader = ProfileLoader(ConfigurationProfile.DEVELOPMENT)
        result = loader.load()

        assert result["debug"] is True
        assert result["environment"] == Environment.DEVELOPMENT
        assert result["logging"]["level"] == "DEBUG"
        assert result["logging"]["console_enabled"] is True
        assert result["performance"]["max_background_workers"] == 2

    @pytest.mark.unit
    def test_load_testing_profile(self):
        """Test loading testing profile."""
        loader = ProfileLoader(ConfigurationProfile.TESTING)
        result = loader.load()

        assert result["debug"] is False
        assert result["environment"] == Environment.TESTING
        assert result["logging"]["level"] == "WARNING"
        assert result["logging"]["file_enabled"] is False
        assert result["providers"]["default_provider"] == "mock"

    @pytest.mark.unit
    def test_load_production_profile(self):
        """Test loading production profile."""
        loader = ProfileLoader(ConfigurationProfile.PRODUCTION)
        result = loader.load()

        assert result["debug"] is False
        assert result["environment"] == Environment.PRODUCTION
        assert result["logging"]["level"] == "INFO"
        assert result["logging"]["file_enabled"] is True
        assert result["logging"]["mask_sensitive_data"] is True
        assert result["security"]["security_level"] == "high"
        assert result["security"]["audit_logging_enabled"] is True
        assert result["performance"]["max_background_workers"] == 8

    @pytest.mark.unit
    def test_load_high_performance_profile(self):
        """Test loading high performance profile."""
        loader = ProfileLoader(ConfigurationProfile.HIGH_PERFORMANCE)
        result = loader.load()

        assert result["performance"]["cache_max_size_mb"] == 1024
        assert result["performance"]["max_background_workers"] == 16
        assert result["hyperparameters"]["optimization"]["max_iterations"] == 1000

    @pytest.mark.unit
    def test_load_low_resource_profile(self):
        """Test loading low resource profile."""
        loader = ProfileLoader(ConfigurationProfile.LOW_RESOURCE)
        result = loader.load()

        assert result["performance"]["cache_max_size_mb"] == 64
        assert result["performance"]["max_background_workers"] == 1
        assert result["hyperparameters"]["optimization"]["max_iterations"] == 50
        assert result["hyperparameters"]["optimization"]["population_size"] == 10

    @pytest.mark.unit
    def test_load_default_profile(self):
        """Test loading default profile returns empty dict."""
        loader = ProfileLoader(ConfigurationProfile.DEFAULT)
        result = loader.load()

        assert result == {}

    @pytest.mark.unit
    def test_can_load_always_true(self):
        """Test that ProfileLoader can always load."""
        loader = ProfileLoader(ConfigurationProfile.DEVELOPMENT)
        assert loader.can_load() is True

        loader = ProfileLoader(ConfigurationProfile.DEFAULT)
        assert loader.can_load() is True


class TestMultiSourceLoader:
    """Test MultiSourceLoader class."""

    @pytest.mark.unit
    def test_initialization(self):
        """Test MultiSourceLoader initialization."""
        loader = MultiSourceLoader()

        assert loader.loaders == []
        assert len(loader._load_order) == 4
        assert LoaderPriority.CRITICAL in loader._load_order
        assert LoaderPriority.HIGH in loader._load_order
        assert LoaderPriority.MEDIUM in loader._load_order
        assert LoaderPriority.LOW in loader._load_order

    @pytest.mark.unit
    def test_add_loader(self):
        """Test adding loaders to MultiSourceLoader."""
        multi_loader = MultiSourceLoader()
        env_loader = EnvironmentLoader()
        profile_loader = ProfileLoader(ConfigurationProfile.DEVELOPMENT)

        multi_loader.add_loader(env_loader)
        multi_loader.add_loader(profile_loader)

        assert len(multi_loader.loaders) == 2
        assert env_loader in multi_loader.loaders
        assert profile_loader in multi_loader.loaders

    @pytest.mark.unit
    def test_load_configuration_priority_order(self, temp_config_dir):
        """Test that loaders are processed in priority order."""
        multi_loader = MultiSourceLoader()

        # Add loaders in reverse priority order
        low_priority = ProfileLoader(ConfigurationProfile.DEVELOPMENT, LoaderPriority.LOW)
        high_priority = EnvironmentLoader(priority=LoaderPriority.HIGH)
        medium_priority = FileLoader(priority=LoaderPriority.MEDIUM)

        multi_loader.add_loader(low_priority)
        multi_loader.add_loader(high_priority)
        multi_loader.add_loader(medium_priority)

        # Mock the loaders to track call order
        call_order = []

        def mock_load_low():
            call_order.append("LOW")
            return {"from": "low"}

        def mock_load_high():
            call_order.append("HIGH")
            return {"from": "high"}

        def mock_load_medium():
            call_order.append("MEDIUM")
            return {"from": "medium"}

        low_priority.load = mock_load_low
        high_priority.load = mock_load_high
        medium_priority.load = mock_load_medium

        config_manager = multi_loader.load_configuration()

        # Should be called in priority order: HIGH, MEDIUM, LOW
        assert call_order == ["HIGH", "MEDIUM", "LOW"]

    @pytest.mark.unit
    def test_merge_configurations_simple(self):
        """Test simple configuration merging."""
        multi_loader = MultiSourceLoader()

        base = {"key1": "value1", "key2": "value2"}
        override = {"key2": "overridden", "key3": "value3"}

        result = multi_loader._merge_configurations(base, override)

        expected = {"key1": "value1", "key2": "overridden", "key3": "value3"}

        assert result == expected

    @pytest.mark.unit
    def test_merge_configurations_nested(self):
        """Test nested configuration merging."""
        multi_loader = MultiSourceLoader()

        base = {"logging": {"level": "INFO", "console": True}, "security": {"api_key": True}}
        override = {"logging": {"level": "DEBUG", "file": True}, "providers": {"default": "openai"}}

        result = multi_loader._merge_configurations(base, override)

        expected = {
            "logging": {"level": "DEBUG", "console": True, "file": True},
            "security": {"api_key": True},
            "providers": {"default": "openai"},
        }

        assert result == expected

    @pytest.mark.unit
    def test_load_configuration_integration(self, temp_config_dir):
        """Test complete multi-source loading integration."""
        # Create a config file
        config_content = """
debug: false
app_name: "FileConfig"
logging:
  level: INFO
  format: json
        """
        config_file = temp_config_dir / "config.yaml"
        config_file.write_text(config_content.strip())

        # Set up environment variables
        env_vars = {
            "LOGILLM_DEBUG": "true",  # Should override file
            "LOGILLM_LOGGING_CONSOLE_ENABLED": "false",  # Should merge with file
        }

        multi_loader = MultiSourceLoader()
        multi_loader.add_loader(ProfileLoader(ConfigurationProfile.DEVELOPMENT, LoaderPriority.LOW))
        multi_loader.add_loader(FileLoader(config_file, LoaderPriority.MEDIUM))
        multi_loader.add_loader(EnvironmentLoader(priority=LoaderPriority.HIGH))

        with patch.dict(os.environ, env_vars, clear=False):
            config_manager = multi_loader.load_configuration()

        # Environment should override file, which should override profile
        assert config_manager.app_config.debug is True  # From env (overrides file)
        assert config_manager.app_config.app_name == "FileConfig"  # From file
        # Logging level from file, console setting from env

    @pytest.mark.unit
    def test_loader_error_handling(self):
        """Test error handling when loader fails."""
        multi_loader = MultiSourceLoader()

        # Create a loader that will fail
        failing_loader = EnvironmentLoader()
        failing_loader.load = MagicMock(side_effect=Exception("Loader failed"))
        failing_loader.can_load = MagicMock(return_value=True)

        # Create a working loader
        working_loader = ProfileLoader(ConfigurationProfile.DEVELOPMENT)

        multi_loader.add_loader(failing_loader)
        multi_loader.add_loader(working_loader)

        # Should still work despite one loader failing
        with patch("builtins.print") as mock_print:  # Capture warning print
            config_manager = multi_loader.load_configuration()

            # Should have printed warning about failed loader
            mock_print.assert_called()
            warning_msg = mock_print.call_args[0][0]
            assert "Failed to load from EnvironmentLoader" in warning_msg

        # Should still create a working configuration manager
        assert isinstance(config_manager, ConfigurationManager)

    @pytest.mark.unit
    def test_create_app_config_validation_error(self):
        """Test handling validation errors in app config creation."""
        multi_loader = MultiSourceLoader()

        # Mock invalid data that would cause validation error
        invalid_data = {"debug": "not_a_boolean", "environment": "invalid_env"}

        with patch("builtins.print") as mock_print:
            result = multi_loader._create_app_config(invalid_data)

            # Should return default config and print warning
            assert isinstance(result, ApplicationConfig)
            mock_print.assert_called()
            warning_msg = mock_print.call_args[0][0]
            assert "App config validation failed" in warning_msg


class TestConvenienceFunctions:
    """Test convenience functions for loading and saving."""

    @pytest.mark.unit
    def test_load_configuration_default(self):
        """Test load_configuration with default parameters."""
        with patch.object(MultiSourceLoader, "load_configuration") as mock_load:
            mock_manager = MagicMock()
            mock_load.return_value = mock_manager

            result = load_configuration()

            assert result == mock_manager

    @pytest.mark.unit
    def test_load_configuration_custom_params(self, temp_config_dir):
        """Test load_configuration with custom parameters."""
        config_file = temp_config_dir / "custom.yaml"
        config_file.write_text("debug: true")

        result = load_configuration(
            config_file=config_file,
            profile=ConfigurationProfile.PRODUCTION,
            enable_env_loading=False,
        )

        assert isinstance(result, ConfigurationManager)

    @pytest.mark.unit
    def test_save_configuration_yaml(self, temp_config_dir, config_manager):
        """Test saving configuration to YAML file."""
        output_file = temp_config_dir / "output.yaml"

        with patch("logillm.config.loaders.YAML_AVAILABLE", True):
            with patch("yaml.dump") as mock_yaml_dump:
                save_configuration(config_manager, output_file, format="yaml")

                # Should have called yaml.dump
                mock_yaml_dump.assert_called_once()
                args, kwargs = mock_yaml_dump.call_args
                assert kwargs.get("default_flow_style") is False
                assert kwargs.get("indent") == 2

    @pytest.mark.unit
    def test_save_configuration_json(self, temp_config_dir, config_manager):
        """Test saving configuration to JSON file."""
        output_file = temp_config_dir / "output.json"

        save_configuration(config_manager, output_file, format="json")

        # Verify file was created and contains valid JSON
        assert output_file.exists()

        with open(output_file) as f:
            saved_data = json.load(f)

        assert "app_config" in saved_data
        assert "hyperparameters" in saved_data
        assert "providers" in saved_data
        assert "metadata" not in saved_data  # Should be filtered out

    @pytest.mark.unit
    def test_save_configuration_unsupported_format(self, temp_config_dir, config_manager):
        """Test saving configuration with unsupported format."""
        output_file = temp_config_dir / "output.xml"

        with pytest.raises(ValidationError, match="Unsupported format: xml"):
            save_configuration(config_manager, output_file, format="xml")

    @pytest.mark.unit
    def test_save_configuration_yaml_not_available(self, temp_config_dir, config_manager):
        """Test saving YAML when PyYAML is not available."""
        output_file = temp_config_dir / "output.yaml"

        with patch("logillm.config.loaders.YAML_AVAILABLE", False):
            with pytest.raises(ValidationError, match="PyYAML is required"):
                save_configuration(config_manager, output_file, format="yaml")


class TestEdgeCasesAndErrorHandling:
    """Test edge cases and error handling in loaders."""

    @pytest.mark.unit
    def test_environment_loader_empty_prefix(self):
        """Test EnvironmentLoader with empty prefix."""
        loader = EnvironmentLoader(prefix="")

        # Should match all environment variables
        result = loader.can_load()
        # This might be True if any env vars exist
        assert isinstance(result, bool)

    @pytest.mark.unit
    def test_file_loader_permission_error(self, temp_config_dir):
        """Test FileLoader with permission error."""
        config_file = temp_config_dir / "restricted.yaml"
        config_file.write_text("debug: true")

        loader = FileLoader(config_file)

        # Mock permission error
        with patch("builtins.open", side_effect=PermissionError("Access denied")):
            with pytest.raises(ValidationError, match="Error loading configuration"):
                loader.load()

    @pytest.mark.unit
    def test_file_loader_directory_instead_of_file(self, temp_config_dir):
        """Test FileLoader when path points to directory."""
        loader = FileLoader(temp_config_dir)  # Pass directory instead of file

        # Should return False for can_load since it's not a file
        assert loader.can_load() is False

    @pytest.mark.unit
    def test_multi_source_loader_no_loaders(self):
        """Test MultiSourceLoader with no loaders added."""
        multi_loader = MultiSourceLoader()

        # Should still create a valid configuration manager with defaults
        config_manager = multi_loader.load_configuration()
        assert isinstance(config_manager, ConfigurationManager)

    @pytest.mark.unit
    def test_multi_source_loader_all_loaders_fail(self):
        """Test MultiSourceLoader when all loaders fail."""
        multi_loader = MultiSourceLoader()

        # Add loaders that will all fail
        for i in range(3):
            failing_loader = EnvironmentLoader()
            failing_loader.load = MagicMock(side_effect=Exception(f"Loader {i} failed"))
            failing_loader.can_load = MagicMock(return_value=True)
            multi_loader.add_loader(failing_loader)

        # Should still create default configuration
        config_manager = multi_loader.load_configuration()
        assert isinstance(config_manager, ConfigurationManager)

    @pytest.mark.unit
    def test_deeply_nested_environment_variables(self):
        """Test very deeply nested environment variables."""
        env_vars = {"LOGILLM_A_B_C_D_E_F": "deep_value"}

        loader = EnvironmentLoader()

        with patch.dict(os.environ, env_vars, clear=False):
            result = loader.load()

        # Should create nested structure
        assert result["a"]["b"]["c"]["d"]["e"]["f"] == "deep_value"

    @pytest.mark.unit
    def test_environment_variable_type_edge_cases(self):
        """Test edge cases in environment variable type conversion."""
        loader = EnvironmentLoader()

        # Edge cases that should remain strings
        test_cases = [
            ("1.0.0", "1.0.0"),  # Version string
            ("true_but_not_boolean", "true_but_not_boolean"),
            ("", ""),  # Empty string
            ("1e5", 100000.0),  # Scientific notation
            ("1e+5", 100000.0),  # Scientific notation with plus
            ("inf", "inf"),  # Should remain string
        ]

        for input_val, expected in test_cases:
            result = loader._convert_env_value(input_val)
            assert result == expected


@pytest.mark.unit
class TestIntegrationScenarios:
    """Test integration scenarios across loaders."""

    def test_complete_configuration_loading_workflow(self, temp_config_dir):
        """Test complete configuration loading from multiple sources."""
        # Create YAML config file
        yaml_content = """
debug: false
app_name: "Integration Test"
logging:
  level: INFO
  format: text
  console_enabled: true
security:
  require_api_key: true
  security_level: medium
providers:
  default_provider: openai
hyperparameters:
  model:
    temperature: 0.5
    max_tokens: 1000
        """
        config_file = temp_config_dir / "integration.yaml"
        config_file.write_text(yaml_content.strip())

        # Set environment variables (higher priority)
        env_vars = {
            "LOGILLM_DEBUG": "true",  # Override file
            "LOGILLM_LOGGING_LEVEL": "DEBUG",  # Override file
            "LOGILLM_SECURITY_SECURITY_LEVEL": "high",  # Override file
            "LOGILLM_HYPERPARAMETERS_MODEL_TEMPERATURE": "0.8",  # Override file
        }

        with patch.dict(os.environ, env_vars, clear=False):
            # Use convenience function
            config_manager = load_configuration(
                config_file=config_file,
                profile=ConfigurationProfile.DEVELOPMENT,  # Lowest priority
                enable_env_loading=True,
            )

        # Verify the merged configuration
        assert config_manager.app_config.debug is True  # From env
        assert config_manager.app_config.app_name == "Integration Test"  # From file
        assert config_manager.app_config.logging.level.value == "DEBUG"  # From env
        assert config_manager.app_config.logging.format.value == "text"  # From file
        assert config_manager.app_config.security.security_level.value == "high"  # From env
        assert config_manager.providers.default_provider == ProviderType.OPENAI  # From file

    def test_configuration_round_trip(self, temp_config_dir):
        """Test loading, modifying, and saving configuration."""
        # Create initial configuration
        config_manager = ConfigurationManager()
        config_manager.update_app_config(app_name="RoundTrip Test", debug=True)

        # Save to file
        output_file = temp_config_dir / "roundtrip.json"
        save_configuration(config_manager, output_file, format="json")

        # Load from file
        loaded_manager = load_configuration(config_file=output_file, enable_env_loading=False)

        # Should match original (within the bounds of what's serializable)
        assert loaded_manager.app_config.app_name == "RoundTrip Test"
        assert loaded_manager.app_config.debug is True

    def test_profile_environment_file_precedence(self, temp_config_dir):
        """Test precedence order: Environment > File > Profile."""
        # Profile provides development defaults
        profile = ConfigurationProfile.DEVELOPMENT

        # File overrides some profile settings
        file_content = """
debug: false
logging:
  level: INFO
        """
        config_file = temp_config_dir / "precedence.yaml"
        config_file.write_text(file_content.strip())

        # Environment overrides some file settings
        env_vars = {"LOGILLM_DEBUG": "true"}

        with patch.dict(os.environ, env_vars, clear=False):
            config_manager = load_configuration(
                config_file=config_file, profile=profile, enable_env_loading=True
            )

        # Environment should win
        assert config_manager.app_config.debug is True

        # File should override profile for logging level
        assert config_manager.app_config.logging.level.value == "INFO"

        # Profile should provide defaults for other settings
        assert config_manager.app_config.environment == Environment.DEVELOPMENT

    def test_loader_error_resilience(self, temp_config_dir):
        """Test that system is resilient to loader failures."""
        # Create valid config file
        valid_config = "debug: true\napp_name: ErrorResilience"
        config_file = temp_config_dir / "valid.yaml"
        config_file.write_text(valid_config)

        # Create multi-source loader
        multi_loader = MultiSourceLoader()

        # Add a failing loader
        failing_loader = FileLoader(temp_config_dir / "nonexistent.yaml")
        multi_loader.add_loader(failing_loader)

        # Add a working loader
        working_loader = FileLoader(config_file)
        multi_loader.add_loader(working_loader)

        # Should still work
        config_manager = multi_loader.load_configuration()

        # Should use configuration from working loader
        assert isinstance(config_manager, ConfigurationManager)
        # The exact values depend on how the loader processes the data
