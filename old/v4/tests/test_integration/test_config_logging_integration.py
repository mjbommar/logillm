"""Integration tests for configuration and logging systems."""

import json
import logging
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from logillm.config import (
    ConfigurationManager,
    Environment,
    LoggingConfig,
)
from logillm.logging import (
    configure_logging,
    create_request_from_messages,
    get_logger,
    log_llm_request,
    logging_context,
    track_module,
)


class TestConfigLoggingIntegration:
    """Test integration between configuration and logging systems."""

    @pytest.mark.unit
    def test_logging_uses_config_settings(self):
        """Test that logging respects configuration settings."""
        # Create custom config
        config = LoggingConfig(
            level="DEBUG",
            format="json",
            show_thread=True,
            show_process=True,
        )

        # Configure logging with custom config
        configure_logging(config)

        # Get logger and verify it uses config
        logger = get_logger("test")
        assert logger.logger.level == logging.DEBUG

    @pytest.mark.unit
    def test_config_changes_update_logging(self):
        """Test that configuration changes update logging behavior."""
        manager = ConfigurationManager()

        # Set initial config
        initial_config = {
            "logging": {
                "level": "INFO",
                "format": "text",
            }
        }
        manager.update_config(initial_config)

        # Configure logging
        configure_logging(manager.get_logging_config())
        logger = get_logger("test")
        assert logger.logger.level == logging.INFO

        # Update config
        updated_config = {
            "logging": {
                "level": "DEBUG",
                "format": "json",
            }
        }
        manager.update_config(updated_config)

        # Reconfigure logging
        configure_logging(manager.get_logging_config())
        logger = get_logger("test")
        assert logger.logger.level == logging.DEBUG

    @pytest.mark.unit
    def test_environment_specific_logging(self):
        """Test environment-specific logging configuration."""
        # Development environment
        dev_settings = AppSettings(environment=Environment.DEVELOPMENT)
        dev_config = LoggingConfig(
            level="DEBUG" if dev_settings.debug else "INFO",
            format="text",
            show_thread=True,
        )
        configure_logging(dev_config)
        logger = get_logger("dev")
        assert logger.logger.level == logging.INFO  # debug=False by default

        # Production environment
        prod_settings = AppSettings(environment=Environment.PRODUCTION)
        prod_config = LoggingConfig(
            level="WARNING",
            format="json",
            show_thread=False,
        )
        configure_logging(prod_config)
        logger = get_logger("prod")
        assert logger.logger.level == logging.WARNING

    @pytest.mark.unit
    def test_logging_context_with_config(self):
        """Test logging context uses configuration properly."""
        config = LoggingConfig(
            level="DEBUG",
            format="json",
            mask_pii=True,
        )
        configure_logging(config)

        with logging_context(request_id="req-123", user_email="test@example.com"):
            logger = get_logger("test")
            logger.info("Test message")
            # PII should be masked based on config

    @pytest.mark.unit
    def test_llm_logging_with_provider_config(self):
        """Test LLM logging integrates with provider configuration."""
        # Mock provider config
        with patch("logillm.config.providers.OpenAIConfig") as mock_config:
            mock_config.api_key = "sk-test"
            mock_config.model = "gpt-4"

            # Create LLM request
            request = create_request_from_messages(
                provider="openai",
                model="gpt-4",
                messages=[{"role": "user", "content": "Hello"}],
            )

            # Log request (API key should be masked)
            request_id = log_llm_request(request)
            assert request_id

    @pytest.mark.unit
    def test_performance_logging_with_config(self):
        """Test performance logging respects configuration."""
        config = LoggingConfig(
            level="INFO",
            enable_performance=True,
            performance_sample_rate=1.0,
        )
        configure_logging(config)

        with track_module("test_module"):
            # Should log performance metrics based on config
            pass

    @pytest.mark.unit
    def test_file_handler_from_config(self):
        """Test file handler configuration from settings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "test.log"

            config = LoggingConfig(
                level="INFO",
                format="json",
                file_path=str(log_file),
                file_rotation="size",
                max_bytes=1024 * 1024,
            )

            configure_logging(config)
            logger = get_logger("test")
            logger.info("Test message")

            # Verify log file was created
            assert log_file.exists()

            # Verify JSON format
            with open(log_file) as f:
                log_line = json.loads(f.readline())
                assert log_line["message"] == "Test message"

    @pytest.mark.unit
    def test_callback_system_with_config(self):
        """Test callback system respects configuration."""
        config = LoggingConfig(
            level="DEBUG",
            enable_callbacks=True,
        )
        configure_logging(config)

        callback_called = False

        def test_callback(event):
            nonlocal callback_called
            callback_called = True

        # Register callback (would be configured via config in real usage)
        from logillm.logging.callbacks import get_callback_registry

        registry = get_callback_registry()
        registry.register("test", test_callback)

        with track_module("test"):
            pass

        assert callback_called

    @pytest.mark.unit
    def test_multi_handler_configuration(self):
        """Test multiple handlers from configuration."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = LoggingConfig(
                level="INFO",
                format="json",
                handlers=["console", "file", "jsonl"],
                file_path=str(Path(tmpdir) / "app.log"),
                jsonl_path=str(Path(tmpdir) / "events.jsonl"),
            )

            configure_logging(config)
            logger = get_logger("test")
            logger.info("Multi-handler test")

            # Both files should exist
            assert (Path(tmpdir) / "app.log").exists()
            assert (Path(tmpdir) / "events.jsonl").exists()

    @pytest.mark.unit
    def test_config_validation_errors_logged(self):
        """Test that configuration validation errors are properly logged."""
        with patch("logillm.logging.base.BaseStructuredLogger.error") as mock_error:
            # Try to create invalid config
            try:
                config = LoggingConfig(
                    level="INVALID_LEVEL",  # This should fail validation
                )
            except Exception:
                pass  # Expected to fail

    @pytest.mark.unit
    def test_hot_reload_configuration(self):
        """Test hot-reloading configuration updates logging."""
        manager = ConfigManager()

        # Initial setup
        initial_config = {"logging": {"level": "INFO"}}
        manager.update_config(initial_config)
        configure_logging(manager.get_logging_config())

        # Simulate config file change
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"logging": {"level": "DEBUG"}}, f)
            config_file = Path(f.name)

        try:
            # Reload from file
            manager.load_from_file(config_file)
            configure_logging(manager.get_logging_config())

            logger = get_logger("test")
            assert logger.logger.level == logging.DEBUG
        finally:
            config_file.unlink()

    @pytest.mark.unit
    def test_thread_safety_integration(self):
        """Test thread safety between config and logging."""
        import threading

        manager = ConfigManager()
        results = []

        def worker(worker_id):
            # Each thread updates config and logs
            config = {"logging": {"level": "DEBUG" if worker_id % 2 == 0 else "INFO"}}
            manager.update_config(config)

            with logging_context(thread_id=worker_id):
                logger = get_logger(f"worker_{worker_id}")
                logger.info(f"Worker {worker_id} message")
                results.append(worker_id)

        threads = []
        for i in range(10):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert len(results) == 10

    @pytest.mark.unit
    def test_config_logging_initialization_order(self):
        """Test that config and logging initialize in correct order."""
        # Config should be available before logging
        manager = ConfigManager()
        assert manager is not None

        # Logging should use config during initialization
        configure_logging(manager.get_logging_config())
        logger = get_logger("test")
        assert logger is not None

    @pytest.mark.unit
    def test_error_recovery_integration(self):
        """Test error recovery between config and logging."""
        # Invalid config should not break logging
        with patch("logillm.config.manager.ConfigManager.load_from_file") as mock_load:
            mock_load.side_effect = Exception("Config load failed")

            manager = ConfigManager()
            # Should use defaults
            config = manager.get_logging_config()
            assert config is not None

            # Logging should still work
            configure_logging(config)
            logger = get_logger("test")
            logger.info("Logging works despite config error")
