"""
Tests for the Explain module.
"""

from typing import Any, Dict

import pytest

from logillm.core.modules.explain import Explain, ExplainConfig, ExplanationStep
from logillm.core.modules.types import DetailLevel, ExecutionContext, ModuleCapability


class TestExplainModule:
    """Test suite for Explain module."""

    def test_explain_creation(self):
        """Test basic module creation."""
        explainer = Explain()
        assert explainer.config is not None
        assert explainer.get_capabilities() == [
            ModuleCapability.REASONING,
            ModuleCapability.EXPLANATION,
        ]
        assert len(explainer.explanation_history) == 0

    def test_explain_with_custom_config(self):
        """Test creation with custom configuration."""
        config = ExplainConfig(
            max_steps=5, detail_level=DetailLevel.DETAILED, include_reasoning=True
        )
        explainer = Explain(config)

        typed_config = explainer.get_config()
        assert typed_config.max_steps == 5
        assert typed_config.detail_level == DetailLevel.DETAILED
        assert typed_config.include_reasoning is True

    def test_explain_task_basic(self):
        """Test basic task explanation."""
        explainer = Explain()
        steps = explainer.explain_task("sort a list of numbers")

        assert len(steps) > 0
        assert all(isinstance(step, ExplanationStep) for step in steps)
        assert all(step.step_number > 0 for step in steps)
        assert all(step.description for step in steps)
        assert all(step.reasoning for step in steps)

    def test_explain_task_with_context(self):
        """Test task explanation with context."""
        explainer = Explain()
        context = {"deadline": "tomorrow", "quality": "high", "required_facts": ["fact1", "fact2"]}
        steps = explainer.explain_task("complete project", context)

        assert len(steps) > 0
        # Check that context influenced the explanation
        full_text = " ".join(step.outcome or "" for step in steps)
        assert any(keyword in full_text.lower() for keyword in ["time", "quality", "deadline"])

    def test_explain_decision(self):
        """Test decision explanation."""
        explainer = Explain()
        options = ["option A", "option B", "option C"]
        steps = explainer.explain_decision("option B", options)

        assert len(steps) > 0
        assert any("option B" in step.description for step in steps)
        assert any("option A" in step.outcome or "option C" in step.outcome for step in steps)

    def test_explain_decision_no_options(self):
        """Test decision explanation without options."""
        explainer = Explain()
        steps = explainer.explain_decision("my choice", [])

        assert len(steps) > 0
        assert any("my choice" in step.description for step in steps)

    @pytest.mark.asyncio
    async def test_explain_async_execution(self):
        """Test async execution through the base interface."""
        explainer = Explain()
        context = ExecutionContext(session_id="test")

        result = await explainer.execute_with_context(context, task="analyze data")

        assert result.success is True
        assert isinstance(result.data, list)
        assert all(isinstance(step, ExplanationStep) for step in result.data)

    @pytest.mark.asyncio
    async def test_explain_decision_async(self):
        """Test async decision explanation."""
        explainer = Explain()
        context = ExecutionContext(session_id="test")

        result = await explainer.execute_with_context(
            context, decision="choice A", options=["choice A", "choice B"]
        )

        assert result.success is True
        assert isinstance(result.data, list)
        steps = result.data
        assert any("choice A" in step.description for step in steps)

    def test_config_max_steps_limit(self):
        """Test that max steps configuration is respected."""
        config = ExplainConfig(max_steps=2)
        explainer = Explain(config)

        steps = explainer.explain_task("complex multi-step task")

        assert len(steps) <= 2

    def test_config_detail_levels(self):
        """Test different detail levels."""
        task = "solve mathematics problem"

        # Basic detail
        basic_explainer = Explain(ExplainConfig(detail_level=DetailLevel.BASIC))
        basic_steps = basic_explainer.explain_task(task)

        # Detailed level
        detailed_explainer = Explain(ExplainConfig(detail_level=DetailLevel.DETAILED))
        detailed_steps = detailed_explainer.explain_task(task)

        # Detailed should generally have more steps
        assert len(detailed_steps) >= len(basic_steps)

    def test_confidence_filtering(self):
        """Test confidence threshold filtering."""
        config = ExplainConfig(min_confidence=0.9)  # High confidence threshold
        explainer = Explain(config)

        steps = explainer.explain_task("simple task")

        # All steps should meet confidence threshold
        assert all(step.confidence >= 0.9 for step in steps)

    def test_explanation_history(self):
        """Test explanation history tracking."""
        explainer = Explain()

        # Generate several explanations
        explainer.explain_task("task 1")
        explainer.explain_decision("decision A", ["A", "B"])

        history = explainer.get_explanation_history()
        assert len(history) == 2

        # Get last explanation
        last = explainer.get_last_explanation()
        assert last is not None
        assert len(last) > 0

    def test_clear_history(self):
        """Test clearing explanation history."""
        explainer = Explain()

        explainer.explain_task("task")
        assert len(explainer.explanation_history) > 0

        explainer.clear_history()
        assert len(explainer.explanation_history) == 0
        assert explainer.get_last_explanation() is None

    def test_format_explanation_text(self):
        """Test text formatting of explanations."""
        explainer = Explain()
        steps = explainer.explain_task("test task")

        formatted = explainer.format_explanation(steps, "text")

        assert "Explanation Steps" in formatted
        assert "Step 1:" in formatted
        assert all(step.description in formatted for step in steps)

    def test_format_explanation_markdown(self):
        """Test markdown formatting of explanations."""
        explainer = Explain()
        steps = explainer.explain_task("test task")

        formatted = explainer.format_explanation(steps, "markdown")

        assert "# Explanation Steps" in formatted
        assert "## Step 1:" in formatted
        assert "**Reasoning:**" in formatted

    def test_format_explanation_html(self):
        """Test HTML formatting of explanations."""
        explainer = Explain()
        steps = explainer.explain_task("test task")

        formatted = explainer.format_explanation(steps, "html")

        assert "<h1>Explanation Steps</h1>" in formatted
        assert "<h2>Step 1:" in formatted
        assert "<strong>Reasoning:</strong>" in formatted
        assert formatted.startswith("<div class='explanation'>")

    def test_prerequisite_inclusion(self):
        """Test prerequisite inclusion in explanations."""
        config = ExplainConfig(include_prerequisites=True, detail_level=DetailLevel.DETAILED)
        explainer = Explain(config)

        steps = explainer.explain_task("complex task with dependencies")

        # Some steps should have prerequisites when detailed mode is enabled
        assert any(step.prerequisites for step in steps[1:])  # Skip first step

    def test_outcome_inclusion(self):
        """Test outcome inclusion configuration."""
        config = ExplainConfig(include_outcomes=False)
        explainer = Explain(config)

        steps = explainer.explain_task("task")

        # With include_outcomes=False, formatted output shouldn't show outcomes
        formatted = explainer.format_explanation(steps, "text")
        assert "Outcome:" not in formatted

    class MockExplainable:
        """Mock object implementing Explainable protocol."""

        def get_explanation_context(self) -> Dict[str, Any]:
            return {
                "type": "mock_object",
                "complexity": "high",
                "features": ["feature1", "feature2"],
            }

    def test_explain_object(self):
        """Test explaining an object that implements Explainable."""
        explainer = Explain()
        mock_obj = self.MockExplainable()

        steps = explainer.explain_object(mock_obj)

        assert len(steps) > 0
        # Should use context from the object
        full_text = " ".join(step.description + " " + step.reasoning for step in steps)
        assert "MockExplainable" in full_text

    @pytest.mark.asyncio
    async def test_generic_explanation(self):
        """Test generic subject explanation."""
        explainer = Explain()
        context = ExecutionContext(session_id="test")

        result = await explainer.execute_with_context(context, subject="machine learning concepts")

        assert result.success is True
        steps = result.data
        assert len(steps) > 0
        assert any("machine learning concepts" in step.description for step in steps)

    def test_step_validation(self):
        """Test that explanation steps are properly validated."""
        explainer = Explain()
        steps = explainer.explain_task("validation test")

        for step in steps:
            # All steps should have required fields
            assert step.step_number > 0
            assert len(step.description) > 0
            assert len(step.reasoning) > 0
            assert 0.0 <= step.confidence <= 1.0
            assert isinstance(step.prerequisites, list)

    def test_requirements_identification(self):
        """Test requirement identification for different task types."""
        explainer = Explain()

        # Test different task types
        sort_task = explainer.explain_task("sort the data")
        search_task = explainer.explain_task("search for information")
        create_task = explainer.explain_task("create a report")

        # Each should have task-appropriate requirements
        sort_explanation = explainer.format_explanation(sort_task, "text")
        search_explanation = explainer.format_explanation(search_task, "text")
        create_explanation = explainer.format_explanation(create_task, "text")

        assert any(
            task_type in sort_explanation.lower() for task_type in ["sort", "data", "criteria"]
        )
        assert any(
            task_type in search_explanation.lower() for task_type in ["search", "criteria", "space"]
        )
        assert any(
            task_type in create_explanation.lower()
            for task_type in ["create", "specification", "resource"]
        )
