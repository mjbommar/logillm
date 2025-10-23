"""
LogiLLM v3 Core Modules - Explain

Provides step-by-step reasoning and explanation capabilities for any task or decision.
The Explain module breaks down complex tasks into understandable steps, showing the
reasoning process behind decisions and actions.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .base import ConfigurableModule
from .types import (
    DetailLevel,
    Explainable,
    ModuleCapability,
)


class ExplanationStep(BaseModel):
    """A single step in an explanation."""

    step_number: int = Field(description="Step number in the explanation")
    description: str = Field(description="Description of this step")
    reasoning: str = Field(description="Why this step is necessary")
    outcome: str | None = Field(default=None, description="Result of this step")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence in this step")
    prerequisites: list[str] = Field(
        default_factory=list, description="Prerequisites for this step"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ExplainConfig(BaseModel):
    """Configuration for the Explain module."""

    max_steps: int = Field(
        default=10, ge=1, le=50, description="Maximum number of explanation steps"
    )
    include_reasoning: bool = Field(default=True, description="Include reasoning for each step")
    detail_level: DetailLevel = Field(default=DetailLevel.MEDIUM, description="Level of detail")
    include_prerequisites: bool = Field(
        default=False, description="Include prerequisites for each step"
    )
    include_outcomes: bool = Field(default=True, description="Include outcomes for each step")
    min_confidence: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Minimum confidence threshold"
    )

    model_config = ConfigDict(use_enum_values=True, arbitrary_types_allowed=True)


class Explain(ConfigurableModule):
    """
    Provides step-by-step reasoning and explanation capabilities.

    The Explain module breaks down complex tasks into understandable steps,
    showing the reasoning process behind decisions and actions. It supports
    different levels of detail and can explain both tasks and decisions.
    """

    ConfigClass = ExplainConfig

    def __init__(self, config: dict[str, Any] | ExplainConfig | None = None):
        """
        Initialize the Explain module.

        Args:
            config: Configuration for the module
        """
        super().__init__(config)
        self.explanation_history: list[list[ExplanationStep]] = []

    def get_capabilities(self) -> list[ModuleCapability]:
        """Return list of module capabilities."""
        return [
            ModuleCapability.REASONING,
            ModuleCapability.EXPLANATION,
        ]

    async def _execute_implementation(self, **kwargs: Any) -> Any:
        """
        Execute the explanation based on provided arguments.

        Args:
            **kwargs: Can include 'task', 'decision', 'options', 'context', etc.

        Returns:
            List of explanation steps or explanation result
        """
        # Extract common arguments
        task = kwargs.get("task")
        decision = kwargs.get("decision")
        options = kwargs.get("options", [])
        context = kwargs.get("context", {})

        if task:
            return await self._explain_task_async(task, context)
        elif decision:
            return await self._explain_decision_async(decision, options, context)
        else:
            # Generic explanation
            subject = kwargs.get("subject", "the given problem")
            return await self._explain_generic_async(subject, context)

    def explain_task(
        self, task: str, context: dict[str, Any] | None = None
    ) -> list[ExplanationStep]:
        """
        Break down a task into explanation steps.

        Args:
            task: The task to explain
            context: Optional context information

        Returns:
            List of explanation steps
        """
        context = context or {}
        steps = self._decompose_task(task, context)

        # Store in history
        self.explanation_history.append(steps)

        return steps

    async def _explain_task_async(
        self, task: str, context: dict[str, Any] | None = None
    ) -> list[ExplanationStep]:
        """Async version of explain_task."""
        return self.explain_task(task, context)

    def explain_decision(
        self, decision: str, options: list[str], context: dict[str, Any] | None = None
    ) -> list[ExplanationStep]:
        """
        Explain why a particular decision was made.

        Args:
            decision: The decision that was made
            options: Available options that were considered
            context: Optional context information

        Returns:
            List of explanation steps
        """
        context = context or {}
        steps = self._analyze_decision(decision, options, context)

        # Store in history
        self.explanation_history.append(steps)

        return steps

    async def _explain_decision_async(
        self, decision: str, options: list[str], context: dict[str, Any] | None = None
    ) -> list[ExplanationStep]:
        """Async version of explain_decision."""
        return self.explain_decision(decision, options, context)

    async def _explain_generic_async(
        self, subject: str, context: dict[str, Any] | None = None
    ) -> list[ExplanationStep]:
        """Explain a generic subject."""
        context = context or {}
        steps = self._create_generic_explanation(subject, context)

        # Store in history
        self.explanation_history.append(steps)

        return steps

    def explain_object(self, obj: Explainable) -> list[ExplanationStep]:
        """
        Explain an object that implements the Explainable protocol.

        Args:
            obj: Object to explain

        Returns:
            List of explanation steps
        """
        context = obj.get_explanation_context()
        # Use the object type as the task
        task = f"understanding {type(obj).__name__}"
        return self.explain_task(task, context)

    def _decompose_task(self, task: str, context: dict[str, Any]) -> list[ExplanationStep]:
        """
        Decompose a task into explanation steps.

        Args:
            task: Task to decompose
            context: Context information

        Returns:
            List of explanation steps
        """
        steps = []
        config = self.get_config()

        # Step 1: Understand the task
        steps.append(
            ExplanationStep(
                step_number=1,
                description=f"Understand what '{task}' involves",
                reasoning="Before solving any problem, we need to clearly understand what is being asked",
                outcome=f"We need to {task.lower()}",
                confidence=0.95,
            )
        )

        # Step 2: Identify requirements
        if config.detail_level in [DetailLevel.MEDIUM, DetailLevel.DETAILED]:
            requirements = self._identify_requirements(task, context)
            steps.append(
                ExplanationStep(
                    step_number=2,
                    description="Identify the requirements and constraints",
                    reasoning="Understanding requirements helps us plan the right approach",
                    outcome=f"Requirements identified: {', '.join(requirements)}",
                    confidence=0.9,
                    prerequisites=["Understanding the task"]
                    if config.include_prerequisites
                    else [],
                )
            )

        # Step 3: Plan the approach
        approach = self._plan_approach(task, context)
        step_num = len(steps) + 1
        steps.append(
            ExplanationStep(
                step_number=step_num,
                description="Plan the approach to solve this task",
                reasoning="Having a clear plan increases chances of success and efficiency",
                outcome=f"Approach: {approach}",
                confidence=0.85,
                prerequisites=["Understanding requirements"]
                if config.include_prerequisites
                else [],
            )
        )

        # Add detailed steps for DETAILED level
        if config.detail_level == DetailLevel.DETAILED:
            detailed_steps = self._create_detailed_steps(task, context)
            for i, detail in enumerate(detailed_steps, start=len(steps) + 1):
                if i > config.max_steps:
                    break
                steps.append(
                    ExplanationStep(
                        step_number=i,
                        description=detail["description"],
                        reasoning=detail["reasoning"],
                        outcome=detail.get("outcome", "Step completed"),
                        confidence=detail.get("confidence", 0.8),
                        prerequisites=detail.get("prerequisites", [])
                        if config.include_prerequisites
                        else [],
                    )
                )

        # Final step: Review and validate
        if len(steps) < config.max_steps:
            steps.append(
                ExplanationStep(
                    step_number=len(steps) + 1,
                    description="Review the solution and validate results",
                    reasoning="Validation ensures our solution meets the original requirements",
                    outcome="Solution validated and ready for implementation",
                    confidence=0.9,
                )
            )

        # Filter by confidence threshold
        if config.min_confidence > 0:
            steps = [step for step in steps if step.confidence >= config.min_confidence]

        return steps[: config.max_steps]

    def _analyze_decision(
        self, decision: str, options: list[str], context: dict[str, Any]
    ) -> list[ExplanationStep]:
        """
        Analyze a decision and explain the reasoning.

        Args:
            decision: The decision made
            options: Available options
            context: Context information

        Returns:
            List of explanation steps
        """
        steps = []
        config = self.get_config()

        # Step 1: Present the decision context
        steps.append(
            ExplanationStep(
                step_number=1,
                description=f"Evaluate the decision: '{decision}'",
                reasoning="We need to understand what decision was made and why",
                outcome=f"Decision to analyze: {decision}",
                confidence=0.95,
            )
        )

        # Step 2: List available options
        if options:
            options_text = ", ".join(options)
            steps.append(
                ExplanationStep(
                    step_number=2,
                    description="Consider all available options",
                    reasoning="Comparing alternatives helps validate the decision quality",
                    outcome=f"Available options were: {options_text}",
                    confidence=0.9,
                )
            )

        # Step 3: Analyze decision criteria
        criteria = self._identify_decision_criteria(decision, options, context)
        steps.append(
            ExplanationStep(
                step_number=len(steps) + 1,
                description="Identify the decision criteria",
                reasoning="Understanding what factors influenced the decision provides insight",
                outcome=f"Key criteria: {', '.join(criteria)}",
                confidence=0.85,
            )
        )

        # Step 4: Evaluate the chosen option
        evaluation = self._evaluate_decision(decision, options, context)
        steps.append(
            ExplanationStep(
                step_number=len(steps) + 1,
                description=f"Evaluate why '{decision}' was selected",
                reasoning="Examining the rationale helps us understand the decision quality",
                outcome=evaluation,
                confidence=0.8,
            )
        )

        # Step 5: Consider trade-offs (for detailed explanations)
        if config.detail_level == DetailLevel.DETAILED and len(steps) < config.max_steps:
            tradeoffs = self._analyze_tradeoffs(decision, options, context)
            steps.append(
                ExplanationStep(
                    step_number=len(steps) + 1,
                    description="Analyze the trade-offs of this decision",
                    reasoning="Understanding trade-offs helps evaluate decision effectiveness",
                    outcome=tradeoffs,
                    confidence=0.75,
                )
            )

        return steps[: config.max_steps]

    def _create_generic_explanation(
        self, subject: str, context: dict[str, Any]
    ) -> list[ExplanationStep]:
        """Create a generic explanation for any subject."""
        steps = []

        steps.append(
            ExplanationStep(
                step_number=1,
                description=f"Examine {subject}",
                reasoning="We need to understand the subject before we can explain it",
                outcome=f"Subject identified: {subject}",
                confidence=0.9,
            )
        )

        steps.append(
            ExplanationStep(
                step_number=2,
                description="Break down the key components",
                reasoning="Understanding components helps explain the whole",
                outcome="Components identified and analyzed",
                confidence=0.8,
            )
        )

        steps.append(
            ExplanationStep(
                step_number=3,
                description="Explain the relationships and interactions",
                reasoning="Relationships show how components work together",
                outcome="Relationships and interactions explained",
                confidence=0.75,
            )
        )

        return steps

    def _identify_requirements(self, task: str, context: dict[str, Any]) -> list[str]:
        """Identify requirements for a task."""
        # Simple heuristic-based requirement identification
        requirements = []

        task_lower = task.lower()

        if any(word in task_lower for word in ["sort", "order", "arrange"]):
            requirements.append("Data to be sorted")
            requirements.append("Sorting criteria")

        if any(word in task_lower for word in ["search", "find", "locate"]):
            requirements.append("Search space or data")
            requirements.append("Search criteria")

        if any(word in task_lower for word in ["analyze", "examine", "study"]):
            requirements.append("Subject matter to analyze")
            requirements.append("Analysis framework")

        if any(word in task_lower for word in ["create", "generate", "build"]):
            requirements.append("Creation specifications")
            requirements.append("Resources and tools")

        # Add context-specific requirements
        if "deadline" in context:
            requirements.append("Time constraints")
        if "budget" in context:
            requirements.append("Budget limitations")
        if "quality" in context:
            requirements.append("Quality standards")

        return requirements or ["Basic understanding of the task"]

    def _plan_approach(self, task: str, context: dict[str, Any]) -> str:
        """Plan an approach for the task."""
        task_lower = task.lower()

        if any(word in task_lower for word in ["sort", "order"]):
            return "Select appropriate sorting algorithm and apply it systematically"
        elif any(word in task_lower for word in ["search", "find"]):
            return "Define search criteria and explore the search space methodically"
        elif any(word in task_lower for word in ["analyze", "examine"]):
            return "Break down into components and examine each part systematically"
        elif any(word in task_lower for word in ["create", "generate"]):
            return "Design the structure and implement step by step"
        else:
            return "Break down into manageable parts and tackle each systematically"

    def _create_detailed_steps(self, task: str, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Create detailed steps for complex tasks."""
        # This would typically integrate with an LLM for more sophisticated decomposition
        # For now, provide generic detailed steps

        return [
            {
                "description": "Gather necessary information and resources",
                "reasoning": "Having the right information and tools is essential for success",
                "outcome": "All required resources are available",
                "confidence": 0.8,
            },
            {
                "description": "Execute the planned approach step by step",
                "reasoning": "Systematic execution reduces errors and improves outcomes",
                "outcome": "Approach executed successfully",
                "confidence": 0.75,
            },
            {
                "description": "Monitor progress and adjust as needed",
                "reasoning": "Monitoring helps identify issues early and allows for corrections",
                "outcome": "Progress monitored and adjustments made",
                "confidence": 0.7,
            },
        ]

    def _identify_decision_criteria(
        self, decision: str, options: list[str], context: dict[str, Any]
    ) -> list[str]:
        """Identify criteria used in making the decision."""
        criteria = []

        # Look for common decision factors in context
        if "cost" in context or "price" in context:
            criteria.append("cost-effectiveness")
        if "time" in context or "deadline" in context:
            criteria.append("time constraints")
        if "quality" in context:
            criteria.append("quality requirements")
        if "risk" in context:
            criteria.append("risk assessment")

        # Default criteria if none found
        if not criteria:
            criteria = ["feasibility", "effectiveness", "alignment with goals"]

        return criteria

    def _evaluate_decision(self, decision: str, options: list[str], context: dict[str, Any]) -> str:
        """Evaluate why a decision was made."""
        if options and decision in options:
            position = options.index(decision) + 1
            total = len(options)
            return f"'{decision}' was selected as option {position} of {total} based on the evaluation criteria"
        else:
            return f"'{decision}' was determined to be the most appropriate choice given the circumstances"

    def _analyze_tradeoffs(self, decision: str, options: list[str], context: dict[str, Any]) -> str:
        """Analyze trade-offs of the decision."""
        return f"Choosing '{decision}' involves trade-offs in terms of resources, time, and alternative benefits that were carefully considered"

    def get_explanation_history(self) -> list[list[ExplanationStep]]:
        """
        Get the history of all explanations generated.

        Returns:
            List of explanation step lists
        """
        return self.explanation_history.copy()

    def clear_history(self) -> None:
        """Clear the explanation history."""
        self.explanation_history.clear()

    def get_last_explanation(self) -> list[ExplanationStep] | None:
        """
        Get the most recent explanation.

        Returns:
            Most recent explanation steps, or None if no history
        """
        return self.explanation_history[-1] if self.explanation_history else None

    def format_explanation(self, steps: list[ExplanationStep], format_type: str = "text") -> str:
        """
        Format explanation steps for display.

        Args:
            steps: Explanation steps to format
            format_type: Format type ('text', 'markdown', 'html')

        Returns:
            Formatted explanation string
        """
        if format_type == "markdown":
            return self._format_as_markdown(steps)
        elif format_type == "html":
            return self._format_as_html(steps)
        else:
            return self._format_as_text(steps)

    def _format_as_text(self, steps: list[ExplanationStep]) -> str:
        """Format steps as plain text."""
        lines = ["Explanation Steps:", "=" * 20]

        for step in steps:
            lines.append(f"\nStep {step.step_number}: {step.description}")
            if self.get_config().include_reasoning and step.reasoning:
                lines.append(f"  Reasoning: {step.reasoning}")
            if self.get_config().include_outcomes and step.outcome:
                lines.append(f"  Outcome: {step.outcome}")

        return "\n".join(lines)

    def _format_as_markdown(self, steps: list[ExplanationStep]) -> str:
        """Format steps as markdown."""
        lines = ["# Explanation Steps", ""]

        for step in steps:
            lines.append(f"## Step {step.step_number}: {step.description}")
            if self.get_config().include_reasoning and step.reasoning:
                lines.append(f"**Reasoning:** {step.reasoning}")
            if self.get_config().include_outcomes and step.outcome:
                lines.append(f"**Outcome:** {step.outcome}")
            lines.append("")

        return "\n".join(lines)

    def _format_as_html(self, steps: list[ExplanationStep]) -> str:
        """Format steps as HTML."""
        lines = ["<div class='explanation'>", "<h1>Explanation Steps</h1>"]

        for step in steps:
            lines.append("<div class='step'>")
            lines.append(f"<h2>Step {step.step_number}: {step.description}</h2>")
            if self.get_config().include_reasoning and step.reasoning:
                lines.append(f"<p><strong>Reasoning:</strong> {step.reasoning}</p>")
            if self.get_config().include_outcomes and step.outcome:
                lines.append(f"<p><strong>Outcome:</strong> {step.outcome}</p>")
            lines.append("</div>")

        lines.append("</div>")
        return "\n".join(lines)


__all__ = [
    "Explain",
    "ExplainConfig",
    "ExplanationStep",
]
