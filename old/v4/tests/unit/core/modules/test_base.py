"""
Tests for the base module functionality.
"""

from typing import List

import pytest

from logillm.core.modules.base import BaseModule, ConfigurableModule
from logillm.core.modules.types import (
    ExecutionContext,
    ModuleCapability,
    ModuleConfig,
    ModuleResult,
)


class MockTestableModule(BaseModule):
    """Test implementation of BaseModule."""

    def __init__(self, config=None):
        super().__init__(config)
        self.execution_results = []

    def get_capabilities(self) -> List[ModuleCapability]:
        return [ModuleCapability.REASONING]

    async def _execute_implementation(self, **kwargs):
        result = kwargs.get("test_data", "test_output")
        if kwargs.get("should_fail", False):
            raise ValueError("Test failure")
        self.execution_results.append(result)
        return result


class TestBaseModule:
    """Test suite for BaseModule."""

    def test_module_creation(self):
        """Test basic module creation."""
        module = MockTestableModule()
        assert module.config is not None
        assert not module.is_initialized
        assert module.get_capabilities() == [ModuleCapability.REASONING]

    def test_module_initialization(self):
        """Test module initialization."""
        module = MockTestableModule()
        context = ExecutionContext(session_id="test_session", user_id="test_user")

        module.initialize(context)

        assert module.is_initialized
        assert module.context["session_id"] == "test_session"
        assert module.context["user_id"] == "test_user"

    def test_module_status(self):
        """Test module status reporting."""
        module = MockTestableModule()
        status = module.get_status()

        assert status["initialized"] is False
        assert status["enabled"] is True
        assert status["capabilities"] == ["reasoning"]
        assert status["execution_count"] == 0

    @pytest.mark.asyncio
    async def test_successful_execution(self):
        """Test successful module execution."""
        module = MockTestableModule()
        context = ExecutionContext(session_id="test")

        result = await module.execute_with_context(context, test_data="success")

        assert result.success is True
        assert result.data == "success"
        assert result.error is None
        assert result.execution_time > 0
        assert module._execution_count == 1

    @pytest.mark.asyncio
    async def test_failed_execution(self):
        """Test failed module execution."""
        module = MockTestableModule()
        context = ExecutionContext(session_id="test")

        result = await module.execute_with_context(context, should_fail=True)

        assert result.success is False
        assert result.data is None
        assert "Test failure" in result.error
        assert result.execution_time > 0

    @pytest.mark.asyncio
    async def test_execution_callbacks(self):
        """Test execution callbacks."""
        module = MockTestableModule()
        context = ExecutionContext(session_id="test")

        callback_results = []

        def sync_callback(result: ModuleResult):
            callback_results.append(("sync", result.success))

        async def async_callback(result: ModuleResult):
            callback_results.append(("async", result.success))

        module.add_callback(sync_callback)
        module.add_callback(async_callback)

        await module.execute_with_context(context, test_data="test")

        assert len(callback_results) == 2
        assert ("sync", True) in callback_results
        assert ("async", True) in callback_results

    def test_callback_management(self):
        """Test callback addition and removal."""
        module = MockTestableModule()

        def test_callback(result):
            pass

        module.add_callback(test_callback)
        assert len(module.callbacks) == 1

        removed = module.remove_callback(test_callback)
        assert removed is True
        assert len(module.callbacks) == 0

        removed = module.remove_callback(test_callback)
        assert removed is False

    @pytest.mark.asyncio
    async def test_disabled_module(self):
        """Test execution of disabled module."""
        config = ModuleConfig(enabled=False)
        module = MockTestableModule(config)
        context = ExecutionContext(session_id="test")

        with pytest.raises(RuntimeError, match="disabled"):
            await module.execute_with_context(context)

    @pytest.mark.asyncio
    async def test_auto_initialization(self):
        """Test automatic initialization on first execution."""
        module = MockTestableModule()
        context = ExecutionContext(session_id="test")

        assert not module.is_initialized

        await module.execute_with_context(context)

        assert module.is_initialized

    def test_module_repr(self):
        """Test module string representation."""
        module = MockTestableModule()
        repr_str = repr(module)

        assert "TestableModule" in repr_str
        assert "initialized=False" in repr_str
        assert "enabled=True" in repr_str
        assert "reasoning" in repr_str


# Test configuration class for ConfigurableModule tests
class MockTestConfig(ModuleConfig):
    test_value: int = 42
    test_string: str = "test"


class TestConfigurableModule:
    """Test suite for ConfigurableModule."""

    class ConfigurableTestModule(ConfigurableModule):
        ConfigClass = MockTestConfig

        def get_capabilities(self):
            return [ModuleCapability.IMPROVEMENT]

        async def _execute_implementation(self, **kwargs):
            return self.get_config().test_value

    def test_configurable_creation_default(self):
        """Test configurable module with default config."""
        module = self.ConfigurableTestModule()

        config = module.get_config()
        assert config.test_value == 42
        assert config.test_string == "test"

    def test_configurable_creation_dict(self):
        """Test configurable module with dict config."""
        module = self.ConfigurableTestModule({"test_value": 100})

        config = module.get_config()
        assert config.test_value == 100
        assert config.test_string == "test"  # Default value

    def test_configurable_creation_model(self):
        """Test configurable module with model config."""
        config_instance = MockTestConfig(test_value=200, test_string="custom")
        module = self.ConfigurableTestModule(config_instance)

        config = module.get_config()
        assert config.test_value == 200
        assert config.test_string == "custom"

    @pytest.mark.asyncio
    async def test_configurable_execution(self):
        """Test execution using typed config."""
        module = self.ConfigurableTestModule({"test_value": 999})
        context = ExecutionContext(session_id="test")

        result = await module.execute_with_context(context)

        assert result.success is True
        assert result.data == 999
