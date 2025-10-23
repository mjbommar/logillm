"""
LogiLLM v3 Core Modules - Refine

Iteratively improves answers through feedback loops and quality assessment.
The Refine module takes initial content and progressively improves it based on
feedback, quality metrics, and refinement criteria.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ...exceptions import UserError
from ...logging import get_logger
from .base import ConfigurableModule
from .types import ModuleCapability, QualityMetric, Refinable

logger = get_logger(__name__)


class RefinementIteration(BaseModel):
    """A single refinement iteration."""

    iteration_number: int = Field(description="Iteration number (1-based)")
    input_content: str = Field(description="Content being refined")
    feedback: str = Field(description="Feedback for improvement")
    output_content: str = Field(description="Refined content")
    quality_score: float = Field(ge=0.0, le=1.0, description="Quality score (0.0 to 1.0)")
    improvements: list[str] = Field(description="List of improvements made")
    metrics: dict[str, float] = Field(default_factory=dict, description="Individual metric scores")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Iteration timestamp"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)


class RefineConfig(BaseModel):
    """Configuration for the Refine module."""

    max_iterations: int = Field(default=3, ge=1, le=10, description="Maximum refinement iterations")
    quality_threshold: float = Field(
        default=0.8, ge=0.0, le=1.0, description="Quality threshold to stop refining"
    )
    improvement_threshold: float = Field(
        default=0.05, ge=0.0, le=1.0, description="Minimum improvement to continue"
    )

    # Quality metrics to evaluate
    feedback_types: list[QualityMetric] = Field(
        default_factory=lambda: [
            QualityMetric.ACCURACY,
            QualityMetric.CLARITY,
            QualityMetric.COMPLETENESS,
        ],
        description="Types of feedback to generate",
    )

    # Weights for different metrics (should sum to 1.0)
    metric_weights: dict[str, float] = Field(
        default_factory=lambda: {
            QualityMetric.ACCURACY.value: 0.4,
            QualityMetric.CLARITY.value: 0.3,
            QualityMetric.COMPLETENESS.value: 0.2,
            QualityMetric.RELEVANCE.value: 0.1,
        },
        description="Weights for combining different quality metrics",
    )

    # Refinement strategies
    enable_style_refinement: bool = Field(
        default=True, description="Enable style and tone refinement"
    )
    enable_structure_refinement: bool = Field(
        default=True, description="Enable structure and organization refinement"
    )
    enable_content_refinement: bool = Field(
        default=True, description="Enable content accuracy and completeness refinement"
    )

    # Early stopping
    enable_early_stopping: bool = Field(default=True, description="Stop if quality doesn't improve")
    patience: int = Field(
        default=2, description="Iterations to wait without improvement before stopping"
    )

    model_config = ConfigDict(use_enum_values=True, arbitrary_types_allowed=True)


class Refine(ConfigurableModule):
    """
    Iteratively improves content through feedback and assessment.

    The Refine module takes initial content and progressively improves it
    based on feedback, quality metrics, and refinement criteria. It supports
    multiple quality dimensions and customizable refinement strategies.
    """

    ConfigClass = RefineConfig

    def __init__(self, config: dict[str, Any] | RefineConfig | None = None):
        """
        Initialize the Refine module.

        Args:
            config: Configuration for the module
        """
        super().__init__(config)
        self.iterations: list[RefinementIteration] = []
        self._custom_feedback_functions: dict[str, Callable[[str, dict[str, Any]], str]] = {}
        self._custom_quality_assessors: dict[str, Callable[[str, dict[str, Any]], float]] = {}

    def get_capabilities(self) -> list[ModuleCapability]:
        """Return list of module capabilities."""
        return [
            ModuleCapability.IMPROVEMENT,
            ModuleCapability.FEEDBACK_PROCESSING,
        ]

    async def _execute_implementation(self, **kwargs: Any) -> Any:
        """
        Execute the refinement process based on provided arguments.

        Args:
            **kwargs: Should include 'content' and optionally 'criteria', 'feedback_func'

        Returns:
            Final refined content or refinement result
        """
        content = kwargs.get("content")
        if not content:
            raise UserError(
                "Content is required for refinement",
                context={"argument": "content"},
                suggestions=["Provide 'content' string to refine"],
            )

        criteria = kwargs.get("criteria", {})
        feedback_func = kwargs.get("feedback_func")
        return_iterations = kwargs.get("return_iterations", False)

        if return_iterations:
            return await self._refine_content_async(content, criteria, feedback_func)
        else:
            iterations = await self._refine_content_async(content, criteria, feedback_func)
            return iterations[-1].output_content if iterations else content

    def refine_content(
        self,
        initial_content: str,
        target_criteria: dict[str, Any] | None = None,
        feedback_func: Callable[[str], str] | None = None,
    ) -> str:
        """
        Refine content iteratively until quality threshold is met.

        Args:
            initial_content: Content to refine
            target_criteria: Criteria for quality assessment
            feedback_func: Optional custom feedback function

        Returns:
            Final refined content
        """
        iterations = self._refine_iteratively(initial_content, target_criteria or {}, feedback_func)
        return iterations[-1].output_content if iterations else initial_content

    async def _refine_content_async(
        self,
        initial_content: str,
        target_criteria: dict[str, Any] | None = None,
        feedback_func: Callable[[str], str] | Callable[[str], Awaitable[str]] | None = None,
    ) -> list[RefinementIteration]:
        """
        Async version of refine_content that returns all iterations.

        Supports both synchronous and asynchronous feedback functions.
        If an async feedback function is provided, it will be awaited each
        iteration; otherwise the sync function will be called directly.
        """
        criteria = target_criteria or {}

        # If feedback_func is async, use the async iterative loop
        if feedback_func and inspect.iscoroutinefunction(feedback_func):
            return await self._refine_iteratively_async(initial_content, criteria, feedback_func)

        # Otherwise fallback to the synchronous loop
        return self._refine_iteratively(initial_content, criteria, feedback_func)  # type: ignore[arg-type]

    async def _refine_iteratively_async(
        self,
        initial_content: str,
        target_criteria: dict[str, Any],
        feedback_func: Callable[[str], Awaitable[str]] | Callable[[str], str] | None = None,
    ) -> list[RefinementIteration]:
        """
        Core refinement logic (async) that iteratively improves content.

        This mirrors _refine_iteratively but awaits the feedback function
        when it returns a coroutine.
        """
        config = self.get_config()
        iterations: list[RefinementIteration] = []
        current_content = initial_content
        best_quality_score = 0.0
        iterations_without_improvement = 0

        for iteration_num in range(1, config.max_iterations + 1):
            # Assess current quality
            quality_score = self.assess_quality(current_content, target_criteria)

            # Check threshold
            if quality_score >= config.quality_threshold:
                iterations.append(
                    RefinementIteration(
                        iteration_number=iteration_num,
                        input_content=current_content,
                        feedback="Quality threshold reached",
                        output_content=current_content,
                        quality_score=quality_score,
                        improvements=["Quality threshold achieved"],
                        metrics=self._calculate_individual_metrics(
                            current_content, target_criteria
                        ),
                    )
                )
                break

            # Generate feedback (await if coroutine)
            if feedback_func:
                fb_val = feedback_func(current_content)
                feedback = await fb_val if inspect.isawaitable(fb_val) else fb_val
            else:
                feedback = self.generate_feedback(current_content, target_criteria)

            # Apply refinements
            refined_content = self._apply_refinements(current_content, feedback, target_criteria)

            # Assess improvement
            new_quality_score = self.assess_quality(refined_content, target_criteria)
            improvement = new_quality_score - quality_score

            # Identify improvements
            improvements = self._identify_improvements(current_content, refined_content, feedback)

            # Record iteration
            iteration = RefinementIteration(
                iteration_number=iteration_num,
                input_content=current_content,
                feedback=feedback,
                output_content=refined_content,
                quality_score=new_quality_score,
                improvements=improvements,
                metrics=self._calculate_individual_metrics(refined_content, target_criteria),
            )
            iterations.append(iteration)

            # Early stopping
            if config.enable_early_stopping:
                if improvement < config.improvement_threshold:
                    iterations_without_improvement += 1
                else:
                    iterations_without_improvement = 0
                    best_quality_score = max(best_quality_score, new_quality_score)

                if iterations_without_improvement >= config.patience:
                    break

            current_content = refined_content

        # Store in history
        self.iterations.extend(iterations)

        return iterations

    def refine_object(self, obj: Refinable, criteria: dict[str, Any]) -> None:
        """
        Refine an object that implements the Refinable protocol.

        Args:
            obj: Object to refine
            criteria: Refinement criteria
        """
        content = obj.get_content()
        refined_content = self.refine_content(content, criteria)
        obj.apply_refinement(refined_content)

    def _refine_iteratively(
        self,
        initial_content: str,
        target_criteria: dict[str, Any],
        feedback_func: Callable[[str], str] | None = None,
    ) -> list[RefinementIteration]:
        """
        Core refinement logic that iteratively improves content.

        Args:
            initial_content: Starting content
            target_criteria: Quality criteria and targets
            feedback_func: Optional custom feedback function

        Returns:
            List of refinement iterations
        """
        config = self.get_config()
        iterations = []
        current_content = initial_content
        best_quality_score = 0.0
        iterations_without_improvement = 0

        for iteration_num in range(1, config.max_iterations + 1):
            # Assess current quality
            quality_score = self.assess_quality(current_content, target_criteria)

            # Check if we've reached the quality threshold
            if quality_score >= config.quality_threshold:
                # Create final iteration
                iterations.append(
                    RefinementIteration(
                        iteration_number=iteration_num,
                        input_content=current_content,
                        feedback="Quality threshold reached",
                        output_content=current_content,
                        quality_score=quality_score,
                        improvements=["Quality threshold achieved"],
                        metrics=self._calculate_individual_metrics(
                            current_content, target_criteria
                        ),
                    )
                )
                break

            # Generate feedback
            if feedback_func:
                feedback = feedback_func(current_content)
            else:
                feedback = self.generate_feedback(current_content, target_criteria)

            # Apply refinements
            refined_content = self._apply_refinements(current_content, feedback, target_criteria)

            # Assess improvement
            new_quality_score = self.assess_quality(refined_content, target_criteria)
            improvement = new_quality_score - quality_score

            # Identify specific improvements made
            improvements = self._identify_improvements(current_content, refined_content, feedback)

            # Create iteration record
            iteration = RefinementIteration(
                iteration_number=iteration_num,
                input_content=current_content,
                feedback=feedback,
                output_content=refined_content,
                quality_score=new_quality_score,
                improvements=improvements,
                metrics=self._calculate_individual_metrics(refined_content, target_criteria),
            )
            iterations.append(iteration)

            # Check for early stopping
            if config.enable_early_stopping:
                if improvement < config.improvement_threshold:
                    iterations_without_improvement += 1
                else:
                    iterations_without_improvement = 0
                    best_quality_score = max(best_quality_score, new_quality_score)

                if iterations_without_improvement >= config.patience:
                    break

            current_content = refined_content

        # Store iterations in module history
        self.iterations.extend(iterations)

        return iterations

    def assess_quality(self, content: str, criteria: dict[str, Any]) -> float:
        """
        Assess the quality of content against criteria.

        Args:
            content: Content to assess
            criteria: Assessment criteria

        Returns:
            Quality score between 0.0 and 1.0
        """
        config = self.get_config()
        metric_scores = self._calculate_individual_metrics(content, criteria)

        # Calculate weighted average
        total_weight = 0.0
        weighted_score = 0.0

        for metric, score in metric_scores.items():
            weight = config.metric_weights.get(metric, 0.0)
            weighted_score += score * weight
            total_weight += weight

        # Normalize if weights don't sum to 1.0
        if total_weight > 0:
            return min(1.0, weighted_score / total_weight)
        else:
            # Fallback: simple average
            return sum(metric_scores.values()) / max(1, len(metric_scores))

    def generate_feedback(self, content: str, criteria: dict[str, Any]) -> str:
        """
        Generate improvement feedback for content.

        Args:
            content: Content to provide feedback on
            criteria: Criteria for feedback

        Returns:
            Feedback text
        """
        config = self.get_config()
        feedback_parts = []

        # Generate feedback for each enabled metric
        for feedback_type in config.feedback_types:
            if feedback_type == QualityMetric.ACCURACY:
                feedback_parts.append(self._generate_accuracy_feedback(content, criteria))
            elif feedback_type == QualityMetric.CLARITY:
                feedback_parts.append(self._generate_clarity_feedback(content, criteria))
            elif feedback_type == QualityMetric.COMPLETENESS:
                feedback_parts.append(self._generate_completeness_feedback(content, criteria))
            elif feedback_type == QualityMetric.RELEVANCE:
                feedback_parts.append(self._generate_relevance_feedback(content, criteria))
            elif feedback_type == QualityMetric.COHERENCE:
                feedback_parts.append(self._generate_coherence_feedback(content, criteria))

        # Add custom feedback if available
        for name, func in self._custom_feedback_functions.items():
            try:
                custom_feedback = func(content, criteria)
                if custom_feedback:
                    feedback_parts.append(f"[{name}] {custom_feedback}")
            except Exception:
                # Skip failed custom feedback functions
                pass

        return " ".join(filter(None, feedback_parts))

    def _calculate_individual_metrics(
        self, content: str, criteria: dict[str, Any]
    ) -> dict[str, float]:
        """Calculate individual quality metric scores."""
        metrics = {}

        # Built-in metrics
        metrics[QualityMetric.ACCURACY.value] = self._assess_accuracy(content, criteria)
        metrics[QualityMetric.CLARITY.value] = self._assess_clarity(content, criteria)
        metrics[QualityMetric.COMPLETENESS.value] = self._assess_completeness(content, criteria)
        metrics[QualityMetric.RELEVANCE.value] = self._assess_relevance(content, criteria)
        metrics[QualityMetric.COHERENCE.value] = self._assess_coherence(content, criteria)

        # Custom metrics
        for name, assessor in self._custom_quality_assessors.items():
            try:
                score = assessor(content, criteria)
                metrics[name] = max(0.0, min(1.0, score))  # Clamp to [0, 1]
            except Exception:
                # Skip failed custom assessors
                pass

        return metrics

    def _apply_refinements(self, content: str, feedback: str, criteria: dict[str, Any]) -> str:
        """
        Apply refinements to content based on feedback.

        Args:
            content: Original content
            feedback: Feedback for improvement
            criteria: Quality criteria

        Returns:
            Refined content
        """
        config = self.get_config()
        refined_content = content

        # Apply different types of refinements based on configuration
        if config.enable_structure_refinement:
            refined_content = self._refine_structure(refined_content, feedback, criteria)

        if config.enable_style_refinement:
            refined_content = self._refine_style(refined_content, feedback, criteria)

        if config.enable_content_refinement:
            refined_content = self._refine_content_accuracy(refined_content, feedback, criteria)

        return refined_content

    def _identify_improvements(
        self, original_content: str, refined_content: str, feedback: str
    ) -> list[str]:
        """Identify what improvements were made."""
        improvements = []

        # Length changes
        if len(refined_content) > len(original_content) * 1.1:
            improvements.append("Expanded content")
        elif len(refined_content) < len(original_content) * 0.9:
            improvements.append("Condensed content")

        # Structure changes
        original_sentences = len(re.findall(r"[.!?]+", original_content))
        refined_sentences = len(re.findall(r"[.!?]+", refined_content))
        if refined_sentences != original_sentences:
            improvements.append("Restructured sentences")

        # Word choice improvements (simple heuristic)
        original_words = set(original_content.lower().split())
        refined_words = set(refined_content.lower().split())
        if len(refined_words - original_words) > len(original_words) * 0.1:
            improvements.append("Improved word choice")

        # Feedback-specific improvements
        if "clarity" in feedback.lower():
            improvements.append("Enhanced clarity")
        if "accuracy" in feedback.lower():
            improvements.append("Improved accuracy")
        if "complete" in feedback.lower():
            improvements.append("Added completeness")

        return improvements or ["General refinement"]

    # Quality assessment methods (heuristic-based for now)
    def _assess_accuracy(self, content: str, criteria: dict[str, Any]) -> float:
        """Assess accuracy of content (simplified heuristic)."""
        # This would typically use more sophisticated methods
        # For now, use simple heuristics

        target_facts = criteria.get("required_facts", [])
        if not target_facts:
            return 0.8  # Default score if no specific facts required

        content_lower = content.lower()
        facts_present = sum(1 for fact in target_facts if str(fact).lower() in content_lower)
        return facts_present / len(target_facts) if target_facts else 0.8

    def _assess_clarity(self, content: str, criteria: dict[str, Any]) -> float:
        """Assess clarity of content."""
        # Simple heuristics for clarity
        sentences = re.split(r"[.!?]+", content)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return 0.0

        # Average sentence length (shorter is generally clearer)
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
        length_score = max(
            0.0, 1.0 - (avg_sentence_length - 15) / 20
        )  # Penalize very long sentences

        # Vocabulary complexity (simple words are clearer)
        total_words = len(content.split())
        complex_words = len([w for w in content.split() if len(w) > 8])
        complexity_score = max(0.0, 1.0 - complex_words / max(1, total_words))

        return (length_score + complexity_score) / 2

    def _assess_completeness(self, content: str, criteria: dict[str, Any]) -> float:
        """Assess completeness of content."""
        required_elements = criteria.get("required_elements", [])
        if not required_elements:
            return 0.8  # Default if no specific requirements

        content_lower = content.lower()
        elements_present = sum(
            1 for element in required_elements if str(element).lower() in content_lower
        )
        return elements_present / len(required_elements) if required_elements else 0.8

    def _assess_relevance(self, content: str, criteria: dict[str, Any]) -> float:
        """Assess relevance of content."""
        topic_keywords = criteria.get("topic_keywords", [])
        if not topic_keywords:
            return 0.8  # Default if no keywords specified

        content_lower = content.lower()
        keywords_present = sum(
            1 for keyword in topic_keywords if str(keyword).lower() in content_lower
        )
        return min(
            1.0, keywords_present / max(1, len(topic_keywords) / 2)
        )  # Allow partial keyword coverage

    def _assess_coherence(self, content: str, criteria: dict[str, Any]) -> float:
        """Assess coherence of content."""
        # Simple heuristic: check for transition words and logical flow
        sentences = re.split(r"[.!?]+", content)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) < 2:
            return 1.0  # Single sentence is coherent by default

        # Look for transition words
        transition_words = [
            "however",
            "therefore",
            "furthermore",
            "moreover",
            "additionally",
            "consequently",
            "meanwhile",
            "similarly",
            "in contrast",
            "for example",
        ]

        content_lower = content.lower()
        transitions_found = sum(1 for word in transition_words if word in content_lower)

        # Score based on presence of transitions (simple heuristic)
        transition_score = min(1.0, transitions_found / max(1, len(sentences) / 3))

        return max(0.6, transition_score)  # Minimum coherence score

    # Refinement methods
    def _refine_structure(self, content: str, feedback: str, criteria: dict[str, Any]) -> str:
        """Refine the structure and organization of content."""
        # This is a simplified implementation
        # In practice, this would use more sophisticated NLP techniques

        sentences = re.split(r"([.!?]+)", content)
        sentences = [s for s in sentences if s.strip()]

        if len(sentences) < 4:
            return content  # Too short to restructure meaningfully

        # Simple reordering heuristic: put shorter sentences first for clarity
        sentence_pairs = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                sentence_pairs.append((sentences[i], sentences[i + 1]))

        # Sort by sentence length (shorter first for clarity)
        sentence_pairs.sort(key=lambda x: len(x[0]))

        restructured = "".join([s + p for s, p in sentence_pairs])
        return restructured

    def _refine_style(self, content: str, feedback: str, criteria: dict[str, Any]) -> str:
        """Refine the style and tone of content."""
        # Simple style improvements
        refined = content

        # Remove redundant phrases
        refined = re.sub(
            r"\b(very Union[very, really] Union[really, quite] quite)\b",
            lambda m: m.group(1).split()[0],
            refined,
        )

        # Improve contractions for more natural flow
        contractions = {
            "do not": "don't",
            "does not": "doesn't",
            "did not": "didn't",
            "will not": "won't",
            "would not": "wouldn't",
            "could not": "couldn't",
            "should not": "shouldn't",
            "cannot": "can't",
        }

        for formal, casual in contractions.items():
            refined = refined.replace(formal, casual)

        return refined

    def _refine_content_accuracy(
        self, content: str, feedback: str, criteria: dict[str, Any]
    ) -> str:
        """Refine content for accuracy and completeness."""
        # This is where you would typically integrate with external knowledge sources
        # For now, just return the content as-is
        return content

    # Feedback generation methods
    def _generate_accuracy_feedback(self, content: str, criteria: dict[str, Any]) -> str:
        """Generate feedback focused on accuracy."""
        accuracy_score = self._assess_accuracy(content, criteria)
        if accuracy_score < 0.7:
            return "Consider verifying facts and adding more precise information."
        elif accuracy_score < 0.9:
            return "Some details could be more accurate or specific."
        return ""

    def _generate_clarity_feedback(self, content: str, criteria: dict[str, Any]) -> str:
        """Generate feedback focused on clarity."""
        clarity_score = self._assess_clarity(content, criteria)
        if clarity_score < 0.7:
            return "Try using simpler language and shorter sentences for better clarity."
        elif clarity_score < 0.9:
            return "Some parts could be explained more clearly."
        return ""

    def _generate_completeness_feedback(self, content: str, criteria: dict[str, Any]) -> str:
        """Generate feedback focused on completeness."""
        completeness_score = self._assess_completeness(content, criteria)
        if completeness_score < 0.7:
            return "Consider adding more details and covering all required elements."
        elif completeness_score < 0.9:
            return "A few more details would make this more complete."
        return ""

    def _generate_relevance_feedback(self, content: str, criteria: dict[str, Any]) -> str:
        """Generate feedback focused on relevance."""
        relevance_score = self._assess_relevance(content, criteria)
        if relevance_score < 0.7:
            return "Focus more on the main topic and remove tangential information."
        elif relevance_score < 0.9:
            return "Stay closer to the main topic."
        return ""

    def _generate_coherence_feedback(self, content: str, criteria: dict[str, Any]) -> str:
        """Generate feedback focused on coherence."""
        coherence_score = self._assess_coherence(content, criteria)
        if coherence_score < 0.7:
            return "Improve the logical flow and add transitions between ideas."
        elif coherence_score < 0.9:
            return "Consider adding transitions to improve flow."
        return ""

    # Customization methods
    def add_custom_feedback_function(
        self, name: str, func: Callable[[str, dict[str, Any]], str]
    ) -> None:
        """
        Add a custom feedback generation function.

        Args:
            name: Name of the feedback function
            func: Function that takes (content, criteria) and returns feedback string
        """
        self._custom_feedback_functions[name] = func

    def add_custom_quality_assessor(
        self, name: str, func: Callable[[str, dict[str, Any]], float]
    ) -> None:
        """
        Add a custom quality assessment function.

        Args:
            name: Name of the quality metric
            func: Function that takes (content, criteria) and returns score 0.0-1.0
        """
        self._custom_quality_assessors[name] = func

    def remove_custom_feedback_function(self, name: str) -> bool:
        """Remove a custom feedback function."""
        return self._custom_feedback_functions.pop(name, None) is not None

    def remove_custom_quality_assessor(self, name: str) -> bool:
        """Remove a custom quality assessor."""
        return self._custom_quality_assessors.pop(name, None) is not None

    # Utility methods
    def get_refinement_history(self) -> list[RefinementIteration]:
        """
        Get the history of all refinement iterations.

        Returns:
            List of refinement iterations
        """
        return self.iterations.copy()

    def clear_history(self) -> None:
        """Clear the refinement history."""
        self.iterations.clear()

    def get_quality_trend(self) -> list[float]:
        """
        Get the quality score trend over iterations.

        Returns:
            List of quality scores from each iteration
        """
        return [iteration.quality_score for iteration in self.iterations]

    def get_best_iteration(self) -> RefinementIteration | None:
        """
        Get the iteration with the highest quality score.

        Returns:
            Best iteration, or None if no iterations
        """
        if not self.iterations:
            return None

        return max(self.iterations, key=lambda x: x.quality_score)


# Predefined refinement profiles
class RefinementProfile:
    """Predefined refinement profiles for common use cases."""

    @classmethod
    def academic(cls) -> RefineConfig:
        """Academic writing refinement profile."""
        return RefineConfig(
            max_iterations=5,
            quality_threshold=0.9,
            feedback_types=[
                QualityMetric.ACCURACY,
                QualityMetric.CLARITY,
                QualityMetric.COHERENCE,
                QualityMetric.COMPLETENESS,
            ],
            metric_weights={
                QualityMetric.ACCURACY.value: 0.4,
                QualityMetric.COHERENCE.value: 0.3,
                QualityMetric.CLARITY.value: 0.2,
                QualityMetric.COMPLETENESS.value: 0.1,
            },
            enable_structure_refinement=True,
            improvement_threshold=0.03,
        )

    @classmethod
    def creative(cls) -> RefineConfig:
        """Creative writing refinement profile."""
        return RefineConfig(
            max_iterations=3,
            quality_threshold=0.75,
            feedback_types=[QualityMetric.CREATIVITY, QualityMetric.ENGAGEMENT, QualityMetric.FLOW],
            metric_weights={
                QualityMetric.CREATIVITY.value: 0.4,
                QualityMetric.ENGAGEMENT.value: 0.3,
                QualityMetric.FLOW.value: 0.3,
            },
            enable_style_refinement=True,
            improvement_threshold=0.05,
        )

    @classmethod
    def technical(cls) -> RefineConfig:
        """Technical documentation refinement profile."""
        return RefineConfig(
            max_iterations=4,
            quality_threshold=0.85,
            feedback_types=[
                QualityMetric.ACCURACY,
                QualityMetric.COMPLETENESS,
                QualityMetric.CLARITY,
            ],
            metric_weights={
                QualityMetric.ACCURACY.value: 0.5,
                QualityMetric.COMPLETENESS.value: 0.3,
                QualityMetric.CLARITY.value: 0.2,
            },
            enable_content_refinement=True,
            enable_structure_refinement=True,
        )


__all__ = [
    "Refine",
    "RefineConfig",
    "RefinementIteration",
    "RefinementProfile",
]
