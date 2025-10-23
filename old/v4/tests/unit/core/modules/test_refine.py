"""
Test suite for Refine module.

Tests the iterative improvement capabilities of the Refine module.
"""

from unittest.mock import AsyncMock, Mock

import pytest

from logillm.core.modules.refine import Refine, RefineConfig
from logillm.core.modules.types import (
    ExecutionContext,
    ModuleCapability,
    QualityMetric,
)


class TestRefineModule:
    """Test suite for Refine module."""

    def test_refine_creation(self):
        """Test Refine module creation with defaults."""
        module = Refine()

        assert module is not None
        config = module.get_config()
        assert isinstance(config, RefineConfig)
        assert config.max_iterations == 3
        assert config.improvement_threshold == 0.05
        assert not module.is_initialized
        assert ModuleCapability.IMPROVEMENT in module.get_capabilities()
        assert ModuleCapability.FEEDBACK_PROCESSING in module.get_capabilities()

    def test_refine_with_custom_config(self):
        """Test Refine module with custom configuration."""
        config = RefineConfig(
            max_iterations=5,
            improvement_threshold=0.2,
            feedback_types=[QualityMetric.ACCURACY, QualityMetric.RELEVANCE],
        )
        module = Refine(config)

        typed_config = module.get_config()
        assert typed_config.max_iterations == 5
        assert typed_config.improvement_threshold == 0.2
        assert QualityMetric.ACCURACY in typed_config.feedback_types

    @pytest.mark.asyncio
    async def test_basic_refinement(self):
        """Test basic content refinement."""
        module = Refine()
        context = ExecutionContext(session_id="test")

        # Mock the signature execution
        module._signature = AsyncMock()
        module._signature.execute = AsyncMock(
            return_value=Mock(
                refined_content="This is improved content.",
                quality_score=0.85,
                improvements_made=["Fixed grammar", "Added clarity"],
                feedback="Content has been improved for clarity and correctness.",
                confidence=0.9,
            )
        )

        result = await module.execute_with_context(context, content="This is content to refine")

        assert result.success is True
        # The specific format of result.data depends on implementation
        # but we can verify the module executed without error

    def test_module_capabilities(self):
        """Test module capability reporting."""
        module = Refine()
        capabilities = module.get_capabilities()

        assert ModuleCapability.IMPROVEMENT in capabilities
        assert ModuleCapability.FEEDBACK_PROCESSING in capabilities
        assert len(capabilities) >= 2

    def test_config_validation(self):
        """Test configuration validation."""
        # Test valid config
        valid_config = RefineConfig(
            max_iterations=5, improvement_threshold=0.15, feedback_types=[QualityMetric.ACCURACY]
        )
        assert valid_config.max_iterations == 5

        # Test invalid max_iterations
        with pytest.raises(ValueError):
            RefineConfig(max_iterations=0)

        # Test invalid improvement_threshold
        with pytest.raises(ValueError):
            RefineConfig(improvement_threshold=-0.1)

    def test_module_initialization(self):
        """Test module initialization."""
        module = Refine()
        context = ExecutionContext(session_id="test")

        assert not module.is_initialized
        module.initialize(context)
        assert module.is_initialized

    def test_module_status(self):
        """Test module status and state management."""
        module = Refine()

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
        module = Refine()
        repr_str = repr(module)

        assert "Refine" in repr_str
        assert "initialized=False" in repr_str
        assert "enabled=True" in repr_str
        assert "improvement" in repr_str or "feedback_processing" in repr_str
