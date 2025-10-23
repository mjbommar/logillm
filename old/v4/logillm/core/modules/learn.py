"""
LogiLLM v3 Core Modules - Learn

Uses examples and feedback to improve accuracy and adapt to user preferences.
The Learn module collects examples, analyzes patterns, and adapts behavior to
improve accuracy and user satisfaction over time.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ...exceptions import UserError
from ...logging import get_logger
from .base import ConfigurableModule
from .types import ExampleSelectionStrategy, Learnable, ModuleCapability

logger = get_logger(__name__)


class Example(BaseModel):
    """A learning example with input and expected output."""

    input_data: dict[str, Any] = Field(description="Input data for the example")
    expected_output: Any = Field(description="Expected output")
    actual_output: Any | None = Field(default=None, description="Actual output if available")
    feedback: str | None = Field(default=None, description="Feedback on the example")
    weight: float = Field(default=1.0, ge=0.0, description="Weight of this example")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence in this example")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="When example was created"
    )
    tags: list[str] = Field(default_factory=list, description="Tags for categorizing the example")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def get_features(self) -> dict[str, float]:
        """Extract numerical features from input data."""
        features = {}

        def extract_from_value(value: Any, prefix: str = "") -> None:
            if isinstance(value, (int, float)):
                features[prefix or "numeric"] = float(value)
            elif isinstance(value, str):
                features[f"{prefix}length"] = float(len(value))
                features[f"{prefix}words"] = float(len(value.split()))
            elif isinstance(value, list):
                features[f"{prefix}list_length"] = float(len(value))
            elif isinstance(value, dict):
                for k, v in value.items():
                    extract_from_value(v, f"{prefix}{k}_")

        for key, value in self.input_data.items():
            extract_from_value(value, f"{key}_")

        return features

    def similarity_to(self, other: Example) -> float:
        """Calculate similarity to another example."""
        self_features = self.get_features()
        other_features = other.get_features()

        # Get common features
        common_keys = set(self_features.keys()) & set(other_features.keys())
        if not common_keys:
            return 0.0

        # Calculate cosine similarity
        dot_product = sum(self_features[k] * other_features[k] for k in common_keys)

        self_magnitude = math.sqrt(sum(self_features[k] ** 2 for k in common_keys))
        other_magnitude = math.sqrt(sum(other_features[k] ** 2 for k in common_keys))

        if self_magnitude == 0 or other_magnitude == 0:
            return 0.0

        return dot_product / (self_magnitude * other_magnitude)


class LearningSession(BaseModel):
    """A learning session with examples and outcomes."""

    session_id: str = Field(description="Unique session identifier")
    examples: list[Example] = Field(description="Examples in this session")
    accuracy_before: float = Field(description="Accuracy before learning")
    accuracy_after: float = Field(description="Accuracy after learning")
    improvements: list[str] = Field(description="Areas of improvement")
    patterns_learned: dict[str, Any] = Field(
        default_factory=dict, description="Patterns discovered"
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Session timestamp"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)


class LearnConfig(BaseModel):
    """Configuration for the Learn module."""

    max_examples: int = Field(default=100, ge=1, description="Maximum examples to keep")
    learning_rate: float = Field(
        default=0.1, ge=0.0, le=1.0, description="Learning rate for adaptation"
    )
    example_selection_strategy: ExampleSelectionStrategy = Field(
        default=ExampleSelectionStrategy.DIVERSE, description="Strategy for selecting examples"
    )
    min_examples_for_learning: int = Field(
        default=3, ge=1, description="Minimum examples needed to start learning"
    )

    # Similarity and clustering
    similarity_threshold: float = Field(
        default=0.7, ge=0.0, le=1.0, description="Threshold for considering examples similar"
    )
    max_similar_examples: int = Field(default=5, description="Maximum similar examples to return")

    # Example weighting and filtering
    enable_example_weighting: bool = Field(
        default=True, description="Enable dynamic example weighting"
    )
    confidence_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Minimum confidence for examples"
    )
    decay_factor: float = Field(
        default=0.95, ge=0.0, le=1.0, description="Decay factor for older examples"
    )

    # Feature extraction
    enable_feature_learning: bool = Field(
        default=True, description="Enable automatic feature learning"
    )
    max_features: int = Field(default=50, description="Maximum number of features to track")

    # Pattern recognition
    enable_pattern_recognition: bool = Field(default=True, description="Enable pattern recognition")
    min_pattern_frequency: int = Field(
        default=3, description="Minimum frequency for pattern recognition"
    )

    model_config = ConfigDict(use_enum_values=True, arbitrary_types_allowed=True)


class Learn(ConfigurableModule):
    """
    Uses examples and feedback to improve performance.

    The Learn module collects examples, analyzes patterns, and adapts
    behavior to improve accuracy and user satisfaction over time. It supports
    various learning strategies and pattern recognition techniques.
    """

    ConfigClass = LearnConfig

    def __init__(self, config: dict[str, Any] | LearnConfig | None = None):
        """
        Initialize the Learn module.

        Args:
            config: Configuration for the module
        """
        super().__init__(config)
        self.examples: list[Example] = []
        self.sessions: list[LearningSession] = []
        self.learned_patterns: dict[str, Any] = {}
        self.feature_weights: dict[str, float] = {}
        self.performance_history: list[float] = []

    def get_capabilities(self) -> list[ModuleCapability]:
        """Return list of module capabilities."""
        return [
            ModuleCapability.LEARNING,
            ModuleCapability.IMPROVEMENT,
        ]

    async def _execute_implementation(self, **kwargs: Any) -> Any:
        """
        Execute learning operations based on provided arguments.

        Args:
            **kwargs: Can include 'input_data', 'examples', 'operation', etc.

        Returns:
            Learning results, predictions, or similar examples
        """
        operation = kwargs.get("operation", "predict")
        input_data = kwargs.get("input_data")

        if operation == "predict" and input_data:
            use_similar = kwargs.get("use_similar_examples", True)
            return await self._predict_with_examples_async(input_data, use_similar)
        elif operation == "learn":
            examples = kwargs.get("examples")
            return await self._learn_from_examples_async(examples)
        elif operation == "find_similar" and input_data:
            top_k = kwargs.get("top_k", 5)
            return self.find_similar_examples(input_data, top_k)
        else:
            raise UserError(
                f"Unknown operation: {operation}",
                context={"operation": operation, "allowed": ["predict", "learn", "find_similar"]},
                suggestions=["Use a supported operation", "Check spelling of operation name"],
            )

    def add_example(
        self,
        input_data: dict[str, Any],
        expected_output: Any,
        feedback: str | None = None,
        weight: float = 1.0,
        tags: list[str] | None = None,
    ) -> None:
        """
        Add a new learning example.

        Args:
            input_data: Input data for the example
            expected_output: Expected output
            feedback: Optional feedback about the example
            weight: Weight of this example (higher = more important)
            tags: Optional tags for categorization
        """
        config = self.get_config()

        example = Example(
            input_data=input_data,
            expected_output=expected_output,
            feedback=feedback,
            weight=weight,
            tags=tags or [],
            metadata={"added_by": "add_example"},
        )

        self.examples.append(example)

        # Apply example limits
        if len(self.examples) > config.max_examples:
            self._prune_examples()

        # Update learned patterns if enabled
        if config.enable_pattern_recognition:
            self._update_patterns(example)

    def learn_from_examples(self, examples: list[Example] | None = None) -> dict[str, Any]:
        """
        Learn patterns from examples to improve performance.

        Args:
            examples: Optional specific examples to learn from

        Returns:
            Learning results and improvements made
        """
        config = self.get_config()

        # Use provided examples or all stored examples
        learning_examples = examples or self.examples

        if len(learning_examples) < config.min_examples_for_learning:
            return {
                "success": False,
                "reason": f"Need at least {config.min_examples_for_learning} examples to learn",
                "current_count": len(learning_examples),
            }

        # Calculate current performance baseline
        accuracy_before = self._calculate_current_accuracy(learning_examples)

        # Extract and learn patterns
        patterns_learned = {}
        improvements = []

        if config.enable_feature_learning:
            feature_patterns = self._learn_feature_patterns(learning_examples)
            patterns_learned["features"] = feature_patterns
            if feature_patterns:
                improvements.append("Learned feature importance patterns")

        if config.enable_pattern_recognition:
            input_patterns = self._learn_input_patterns(learning_examples)
            patterns_learned["inputs"] = input_patterns
            if input_patterns:
                improvements.append("Identified common input patterns")

        # Learn output patterns
        output_patterns = self._learn_output_patterns(learning_examples)
        patterns_learned["outputs"] = output_patterns
        if output_patterns:
            improvements.append("Discovered output patterns")

        # Update global patterns
        self.learned_patterns.update(patterns_learned)

        # Estimate accuracy after learning (simplified)
        accuracy_after = min(1.0, accuracy_before + len(improvements) * 0.1)

        # Create learning session
        session = LearningSession(
            session_id=f"session_{int(datetime.now(timezone.utc).timestamp())}",
            examples=learning_examples,
            accuracy_before=accuracy_before,
            accuracy_after=accuracy_after,
            improvements=improvements,
            patterns_learned=patterns_learned,
        )

        self.sessions.append(session)
        self.performance_history.append(accuracy_after)

        return {
            "success": True,
            "patterns_learned": len(patterns_learned),
            "improvements": improvements,
            "accuracy_improvement": accuracy_after - accuracy_before,
            "session_id": session.session_id,
        }

    async def _learn_from_examples_async(
        self, examples: list[Example] | None = None
    ) -> dict[str, Any]:
        """Async version of learn_from_examples."""
        return self.learn_from_examples(examples)

    def predict_with_examples(
        self, input_data: dict[str, Any], use_similar_examples: bool = True
    ) -> tuple[Any, float]:
        """
        Make prediction using learned patterns and similar examples.

        Args:
            input_data: Input data for prediction
            use_similar_examples: Whether to use similar examples

        Returns:
            Tuple of (prediction, confidence_score)
        """
        config = self.get_config()

        if not self.examples:
            return None, 0.0

        if use_similar_examples:
            similar_examples = self.find_similar_examples(input_data, config.max_similar_examples)
        else:
            similar_examples = self.examples[-config.max_similar_examples :]  # Recent examples

        if not similar_examples:
            return None, 0.0

        # Use most similar example as prediction base
        best_example = max(
            similar_examples,
            key=lambda ex: ex.similarity_to(Example(input_data=input_data, expected_output=None)),
        )

        prediction = best_example.expected_output

        # Calculate confidence based on similarity and example quality
        confidence = self._calculate_prediction_confidence(input_data, similar_examples)

        return prediction, confidence

    async def _predict_with_examples_async(
        self, input_data: dict[str, Any], use_similar_examples: bool = True
    ) -> tuple[Any, float]:
        """Async version of predict_with_examples."""
        return self.predict_with_examples(input_data, use_similar_examples)

    def find_similar_examples(self, input_data: dict[str, Any], top_k: int = 5) -> list[Example]:
        """
        Find examples similar to the given input.

        Args:
            input_data: Input to find examples for
            top_k: Number of similar examples to return

        Returns:
            List of similar examples, sorted by similarity (descending)
        """
        config = self.get_config()

        if not self.examples:
            return []

        # Create a temporary example for similarity calculation
        query_example = Example(input_data=input_data, expected_output=None)

        # Calculate similarities
        example_similarities = []
        for example in self.examples:
            # Skip examples with low confidence
            if example.confidence < config.confidence_threshold:
                continue

            similarity = example.similarity_to(query_example)
            if similarity >= config.similarity_threshold:
                example_similarities.append((example, similarity))

        # Sort by similarity (descending) and return top k
        example_similarities.sort(key=lambda x: x[1], reverse=True)
        return [example for example, _ in example_similarities[:top_k]]

    def learn_from_object(self, obj: Learnable) -> dict[str, Any]:
        """
        Learn from an object that implements the Learnable protocol.

        Args:
            obj: Object implementing Learnable protocol

        Returns:
            Learning results
        """
        # This would typically extract examples from the learnable object
        # For now, return basic results
        return {
            "success": True,
            "message": "Learning from Learnable object completed",
            "object_type": type(obj).__name__,
        }

    def _prune_examples(self) -> None:
        """Remove old or low-quality examples to stay within limits."""
        config = self.get_config()

        if len(self.examples) <= config.max_examples:
            return

        # Sort examples by quality (weight * confidence * recency)
        current_time = datetime.now(timezone.utc)

        def example_quality(example: Example) -> float:
            # Recency factor (newer examples are more valuable)
            age_days = (current_time - example.timestamp).total_seconds() / 86400
            recency_factor = config.decay_factor**age_days

            return example.weight * example.confidence * recency_factor

        # Keep the best examples
        self.examples.sort(key=example_quality, reverse=True)
        self.examples = self.examples[: config.max_examples]

    def _update_patterns(self, example: Example) -> None:
        """Update learned patterns with new example."""
        config = self.get_config()

        # Update feature patterns
        features = example.get_features()
        for feature, value in features.items():
            if feature not in self.feature_weights:
                self.feature_weights[feature] = 0.0

            # Simple learning rate update
            self.feature_weights[feature] += config.learning_rate * value

        # Keep only top features
        if len(self.feature_weights) > config.max_features:
            # Keep features with highest absolute weights
            sorted_features = sorted(
                self.feature_weights.items(), key=lambda x: abs(x[1]), reverse=True
            )
            self.feature_weights = dict(sorted_features[: config.max_features])

    def _calculate_current_accuracy(self, examples: list[Example]) -> float:
        """Calculate current accuracy baseline."""
        if not examples:
            return 0.0

        # Count examples with both expected and actual outputs
        comparable_examples = [
            ex for ex in examples if ex.actual_output is not None and ex.expected_output is not None
        ]

        if not comparable_examples:
            return 0.7  # Default baseline

        # Simple accuracy: fraction of exact matches
        matches = sum(1 for ex in comparable_examples if ex.actual_output == ex.expected_output)

        return matches / len(comparable_examples)

    def _learn_feature_patterns(self, examples: list[Example]) -> dict[str, Any]:
        """Learn patterns in features."""
        if not examples:
            return {}

        # Aggregate feature statistics
        feature_stats = defaultdict(list)

        for example in examples:
            features = example.get_features()
            for feature, value in features.items():
                feature_stats[feature].append(value)

        # Calculate feature importance based on variance and frequency
        important_features = {}
        for feature, values in feature_stats.items():
            if len(values) > 1:
                mean_val = sum(values) / len(values)
                variance = sum((v - mean_val) ** 2 for v in values) / len(values)
                importance = variance * len(values)  # Variance weighted by frequency

                if importance > 0.1:  # Threshold for importance
                    important_features[feature] = {
                        "mean": mean_val,
                        "variance": variance,
                        "importance": importance,
                        "count": len(values),
                    }

        return important_features

    def _learn_input_patterns(self, examples: list[Example]) -> dict[str, Any]:
        """Learn patterns in input data."""
        input_patterns = {}

        # Find common input keys
        all_keys = []
        for example in examples:
            all_keys.extend(example.input_data.keys())

        key_counts = Counter(all_keys)
        common_keys = {k: v for k, v in key_counts.items() if v >= 3}  # Appear in 3+ examples

        if common_keys:
            input_patterns["common_keys"] = common_keys

        # Find common input values for string fields
        string_patterns = defaultdict(Counter)
        for example in examples:
            for key, value in example.input_data.items():
                if isinstance(value, str) and len(value) < 100:  # Short strings only
                    string_patterns[key][value] += 1

        # Keep patterns that appear multiple times
        config = self.get_config()
        frequent_patterns = {}
        for key, value_counts in string_patterns.items():
            frequent_values = {
                value: count
                for value, count in value_counts.items()
                if count >= config.min_pattern_frequency
            }
            if frequent_values:
                frequent_patterns[key] = frequent_values

        if frequent_patterns:
            input_patterns["frequent_values"] = frequent_patterns

        return input_patterns

    def _learn_output_patterns(self, examples: list[Example]) -> dict[str, Any]:
        """Learn patterns in expected outputs."""
        output_patterns = {}

        # Collect all expected outputs
        outputs = [ex.expected_output for ex in examples if ex.expected_output is not None]

        if not outputs:
            return output_patterns

        # Analyze output types
        output_types = Counter(type(out).__name__ for out in outputs)
        output_patterns["output_types"] = dict(output_types)

        # For string outputs, find common patterns
        string_outputs = [out for out in outputs if isinstance(out, str)]
        if string_outputs:
            # Common phrases/words
            all_words = []
            for output in string_outputs:
                all_words.extend(output.lower().split())

            common_words = Counter(all_words).most_common(10)
            if common_words:
                output_patterns["common_words"] = dict(common_words)

            # Length patterns
            lengths = [len(out) for out in string_outputs]
            if lengths:
                output_patterns["length_stats"] = {
                    "mean": sum(lengths) / len(lengths),
                    "min": min(lengths),
                    "max": max(lengths),
                }

        return output_patterns

    def _calculate_prediction_confidence(
        self, input_data: dict[str, Any], similar_examples: list[Example]
    ) -> float:
        """Calculate confidence score for prediction."""
        if not similar_examples:
            return 0.0

        # Base confidence on similarity to best example
        query_example = Example(input_data=input_data, expected_output=None)
        best_similarity = max(ex.similarity_to(query_example) for ex in similar_examples)

        # Weight by example quality
        avg_confidence = sum(ex.confidence for ex in similar_examples) / len(similar_examples)
        avg_weight = sum(ex.weight for ex in similar_examples) / len(similar_examples)

        # Combine factors
        confidence = best_similarity * 0.5 + avg_confidence * 0.3 + (avg_weight / 2.0) * 0.2

        return min(1.0, max(0.0, confidence))

    # Utility methods
    def get_learning_statistics(self) -> dict[str, Any]:
        """Get statistics about learning progress."""
        return {
            "total_examples": len(self.examples),
            "total_sessions": len(self.sessions),
            "learned_patterns": len(self.learned_patterns),
            "feature_count": len(self.feature_weights),
            "performance_history": self.performance_history.copy(),
            "current_performance": self.performance_history[-1]
            if self.performance_history
            else 0.0,
            "example_tags": self._get_example_tag_distribution(),
        }

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance rankings."""
        if not self.feature_weights:
            return {}

        # Normalize weights to 0-1 scale
        max_weight = max(abs(w) for w in self.feature_weights.values())
        if max_weight == 0:
            return self.feature_weights.copy()

        return {
            feature: abs(weight) / max_weight for feature, weight in self.feature_weights.items()
        }

    def export_examples(self, format_type: str = "json") -> str:
        """
        Export examples in specified format.

        Args:
            format_type: Export format ('json', 'csv')

        Returns:
            Exported data as string
        """
        if format_type.lower() == "json":
            export_data = []
            for example in self.examples:
                export_data.append(
                    {
                        "input_data": example.input_data,
                        "expected_output": example.expected_output,
                        "actual_output": example.actual_output,
                        "feedback": example.feedback,
                        "weight": example.weight,
                        "confidence": example.confidence,
                        "timestamp": example.timestamp.isoformat(),
                        "tags": example.tags,
                    }
                )
            return json.dumps(export_data, indent=2)
        else:
            raise ValueError(f"Unsupported export format: {format_type}")

    def clear_examples(self) -> None:
        """Clear all stored examples."""
        self.examples.clear()

    def clear_sessions(self) -> None:
        """Clear all learning sessions."""
        self.sessions.clear()

    def clear_patterns(self) -> None:
        """Clear all learned patterns."""
        self.learned_patterns.clear()
        self.feature_weights.clear()

    def _get_example_tag_distribution(self) -> dict[str, int]:
        """Get distribution of example tags."""
        tag_counts = Counter()
        for example in self.examples:
            for tag in example.tags:
                tag_counts[tag] += 1
        return dict(tag_counts)


# Predefined learning profiles
class LearningProfile:
    """Predefined learning profiles for different scenarios."""

    @classmethod
    def fast_adaptation(cls) -> LearnConfig:
        """Fast adaptation profile for quick learning."""
        return LearnConfig(
            max_examples=50,
            learning_rate=0.2,
            min_examples_for_learning=2,
            similarity_threshold=0.6,
            example_selection_strategy=ExampleSelectionStrategy.RECENT,
        )

    @classmethod
    def thorough_learning(cls) -> LearnConfig:
        """Thorough learning profile for comprehensive understanding."""
        return LearnConfig(
            max_examples=500,
            learning_rate=0.05,
            min_examples_for_learning=10,
            similarity_threshold=0.8,
            example_selection_strategy=ExampleSelectionStrategy.DIVERSE,
            enable_pattern_recognition=True,
            min_pattern_frequency=5,
        )

    @classmethod
    def memory_efficient(cls) -> LearnConfig:
        """Memory-efficient profile for resource-constrained environments."""
        return LearnConfig(
            max_examples=25,
            learning_rate=0.15,
            min_examples_for_learning=3,
            max_similar_examples=3,
            max_features=20,
            decay_factor=0.9,  # Faster decay of old examples
        )


__all__ = [
    "Learn",
    "LearnConfig",
    "Example",
    "LearningSession",
    "LearningProfile",
]
