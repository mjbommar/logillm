"""
Test suite for Act module.

Tests the tool integration and action execution capabilities of the Act module.
"""

from unittest.mock import AsyncMock, Mock

import pytest

from logillm.core.modules.act import Act, ActConfig
from logillm.core.modules.types import (
    ExecutionContext,
    ModuleCapability,
)


class TestActModule:
    """Test suite for Act module."""

    def test_act_creation(self):
        """Test Act module creation with defaults."""
        module = Act()

        assert module is not None
        config = module.get_config()
        assert isinstance(config, ActConfig)
        assert config.max_retries == 2  # Default from ActConfig
        assert config.timeout == 30.0  # Default from ActConfig
        assert not module.is_initialized
        assert ModuleCapability.EXECUTION in module.get_capabilities()
        assert ModuleCapability.TOOL_INTEGRATION in module.get_capabilities()

    def test_act_with_custom_config(self):
        """Test Act module with custom configuration."""
        config = ActConfig(
            max_retries=5, timeout=60.0, parallel_execution=True, safety_checks=False
        )
        module = Act(config)

        typed_config = module.get_config()
        assert typed_config.max_retries == 5
        assert typed_config.timeout == 60.0
        assert typed_config.parallel_execution is True
        assert typed_config.safety_checks is False

    @pytest.mark.asyncio
    async def test_basic_execution(self):
        """Test basic module execution."""
        module = Act()
        context = ExecutionContext(session_id="test")

        # Mock the signature execution
        module._signature = AsyncMock()
        module._signature.execute = AsyncMock(
            return_value=Mock(
                success=True,
                output="Action executed successfully",
                metadata={"actions_performed": 1},
            )
        )

        result = await module.execute_with_context(context, action="Execute a simple task")

        assert result.success is True
        # The specific format of result.data depends on implementation
        # but we can verify the module executed without error

    def test_module_capabilities(self):
        """Test module capability reporting."""
        module = Act()
        capabilities = module.get_capabilities()

        assert ModuleCapability.EXECUTION in capabilities
        assert ModuleCapability.TOOL_INTEGRATION in capabilities
        assert len(capabilities) >= 2

    def test_config_validation(self):
        """Test configuration validation."""
        # Test valid config
        valid_config = ActConfig(max_retries=5, timeout=120.0, parallel_execution=True)
        assert valid_config.max_retries == 5

        # Test that ActConfig accepts various values (no validation constraints)
        # Negative values are allowed (no constraints in model)
        config_negative = ActConfig(max_retries=-1)
        assert config_negative.max_retries == -1

        # Zero timeout is allowed
        config_zero = ActConfig(timeout=0)
        assert config_zero.timeout == 0

    def test_module_initialization(self):
        """Test module initialization."""
        module = Act()
        context = ExecutionContext(session_id="test")

        assert not module.is_initialized
        module.initialize(context)
        assert module.is_initialized

    def test_module_status(self):
        """Test module status and state management."""
        module = Act()

        # Test initial state
        status = module.get_status()
        assert status["enabled"] is True
        assert status["initialized"] is False

        # Test status content
        assert "capabilities" in status
        assert "execution_count" in status
        assert status["execution_count"] == 0

    def test_module_repr(self):
        """Test string representation."""
        module = Act()
        repr_str = repr(module)

        assert "Act" in repr_str
        assert "initialized=False" in repr_str
        assert "enabled=True" in repr_str
        assert "execution" in repr_str or "tool_integration" in repr_str
