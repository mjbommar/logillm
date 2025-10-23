"""
Test suite for Learn module.

Tests the example-based learning capabilities of the Learn module.
"""


import pytest

from logillm.core.modules.learn import Learn, LearnConfig
from logillm.core.modules.types import (
    ExampleSelectionStrategy,
    ExecutionContext,
    ModuleCapability,
)


class TestLearnModule:
    """Test suite for Learn module."""

    def test_learn_creation(self):
        """Test Learn module creation with defaults."""
        module = Learn()

        assert module is not None
        config = module.get_config()
        assert isinstance(config, LearnConfig)
        assert config.max_examples == 100
        assert config.similarity_threshold == 0.7
        assert not module.is_initialized
        assert ModuleCapability.LEARNING in module.get_capabilities()
        assert ModuleCapability.IMPROVEMENT in module.get_capabilities()

    def test_learn_with_custom_config(self):
        """Test Learn module with custom configuration."""
        config = LearnConfig(
            max_examples=5,
            similarity_threshold=0.8,
            example_selection_strategy=ExampleSelectionStrategy.DIVERSE,
        )
        module = Learn(config)

        typed_config = module.get_config()
        assert typed_config.max_examples == 5
        assert typed_config.similarity_threshold == 0.8
        assert typed_config.example_selection_strategy == ExampleSelectionStrategy.DIVERSE

    @pytest.mark.asyncio
    async def test_basic_learning(self):
        """Test basic learning from examples."""
        module = Learn()
        context = ExecutionContext(session_id="test")

        # Test learning with operation parameter
        result = await module.execute_with_context(context, operation="learn", examples=[])

        assert result.success is True

    def test_module_capabilities(self):
        """Test module capability reporting."""
        module = Learn()
        capabilities = module.get_capabilities()

        assert ModuleCapability.LEARNING in capabilities
        assert ModuleCapability.IMPROVEMENT in capabilities
        assert len(capabilities) >= 2

    def test_config_validation(self):
        """Test configuration validation."""
        # Test valid config
        valid_config = LearnConfig(
            max_examples=20,
            similarity_threshold=0.75,
            selection_strategy=ExampleSelectionStrategy.DIVERSE,
        )
        assert valid_config.max_examples == 20

        # Test invalid max_examples
        with pytest.raises(ValueError):
            LearnConfig(max_examples=0)

        # Test invalid similarity_threshold
        with pytest.raises(ValueError):
            LearnConfig(similarity_threshold=1.5)

    def test_module_initialization(self):
        """Test module initialization."""
        module = Learn()
        context = ExecutionContext(session_id="test")

        assert not module.is_initialized
        module.initialize(context)
        assert module.is_initialized

    def test_module_status(self):
        """Test module status and state management."""
        module = Learn()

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
        module = Learn()
        repr_str = repr(module)

        assert "Learn" in repr_str
        assert "initialized=False" in repr_str
        assert "enabled=True" in repr_str
        assert "learning" in repr_str or "improvement" in repr_str
