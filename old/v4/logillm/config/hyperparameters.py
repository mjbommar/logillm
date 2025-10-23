"""
Hyperparameter definitions and validation for LogiLLM v3.

This module provides comprehensive hyperparameter configuration with validation,
constraints, and change tracking for optimization workflows.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .base import BaseLogillmSettings, ConfigurationChange, validate_probability, validate_range


class HyperparameterType(str, Enum):
    """Types of hyperparameters for validation and optimization."""

    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    STRING = "string"
    CATEGORICAL = "categorical"
    LIST = "list"


class OptimizationStrategy(str, Enum):
    """Optimization strategies for hyperparameter tuning."""

    RANDOM = "random"
    GRID = "grid"
    BAYESIAN = "bayesian"
    EVOLUTIONARY = "evolutionary"
    GRADIENT_BASED = "gradient_based"
    HYBRID = "hybrid"


class ModelHyperparameters(BaseModel):
    """Core model hyperparameters with validation."""

    # Validate assignment so runtime updates are checked
    model_config = {"validate_assignment": True}

    # Generation parameters
    temperature: float = Field(
        default=0.7, description="Sampling temperature for generation randomness", ge=0.0, le=2.0
    )

    top_p: float = Field(default=0.9, description="Nucleus sampling threshold", ge=0.0, le=1.0)

    top_k: int | None = Field(default=None, description="Top-k sampling limit", ge=1)

    max_tokens: int = Field(default=2048, description="Maximum tokens to generate", ge=1, le=128000)

    frequency_penalty: float = Field(
        default=0.0, description="Frequency penalty for repetition reduction", ge=-2.0, le=2.0
    )

    presence_penalty: float = Field(
        default=0.0, description="Presence penalty for topic diversity", ge=-2.0, le=2.0
    )

    # Reasoning parameters
    reasoning_depth: int = Field(
        default=3, description="Maximum reasoning chain depth", ge=1, le=10
    )

    confidence_threshold: float = Field(
        default=0.7, description="Minimum confidence for accepting outputs", ge=0.0, le=1.0
    )

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        """Validate temperature in [0.0, 2.0]."""
        return validate_range(v, min_val=0.0, max_val=2.0, field_name="temperature")

    @field_validator("top_p", "confidence_threshold")
    @classmethod
    def validate_probabilities(cls, v: float) -> float:
        """Ensure probability-like values are valid (0.0 - 1.0)."""
        return validate_probability(v)


class OptimizationHyperparameters(BaseModel):
    """Hyperparameters for optimization algorithms."""

    # General optimization
    max_iterations: int = Field(
        default=100, description="Maximum optimization iterations", ge=1, le=10000
    )

    convergence_threshold: float = Field(
        default=0.001, description="Convergence threshold for stopping", ge=1e-10, le=1.0
    )

    early_stopping_patience: int = Field(
        default=10, description="Iterations without improvement before stopping", ge=1, le=1000
    )

    # Search space configuration
    search_strategy: OptimizationStrategy = Field(
        default=OptimizationStrategy.BAYESIAN, description="Strategy for hyperparameter search"
    )

    population_size: int = Field(
        default=20, description="Population size for evolutionary algorithms", ge=2, le=1000
    )

    mutation_rate: float = Field(
        default=0.1, description="Mutation rate for evolutionary algorithms", ge=0.0, le=1.0
    )

    crossover_rate: float = Field(
        default=0.8, description="Crossover rate for evolutionary algorithms", ge=0.0, le=1.0
    )

    # Learning rate schedules
    learning_rate: float = Field(
        default=0.01,
        description="Base learning rate for gradient-based optimization",
        ge=1e-6,
        le=1.0,
    )

    learning_rate_decay: float = Field(
        default=0.9, description="Learning rate decay factor", ge=0.1, le=1.0
    )


class PerformanceHyperparameters(BaseModel):
    """Hyperparameters for performance optimization."""

    # Batching and parallelization
    batch_size: int = Field(
        default=32, description="Batch size for parallel processing", ge=1, le=1000
    )

    max_concurrent_requests: int = Field(
        default=10, description="Maximum concurrent API requests", ge=1, le=100
    )

    request_timeout: float = Field(
        default=30.0, description="Timeout for individual requests in seconds", ge=1.0, le=300.0
    )

    # Retry and reliability
    max_retries: int = Field(
        default=3, description="Maximum number of retries for failed requests", ge=0, le=10
    )

    retry_delay: float = Field(
        default=1.0, description="Base delay between retries in seconds", ge=0.1, le=60.0
    )

    exponential_backoff: bool = Field(
        default=True, description="Use exponential backoff for retries"
    )

    # Caching
    cache_enabled: bool = Field(default=True, description="Enable response caching")

    cache_ttl: int = Field(
        default=3600, description="Cache time-to-live in seconds", ge=60, le=86400
    )


class HyperparameterConstraint(BaseModel):
    """Defines constraints for hyperparameter optimization."""

    parameter_name: str = Field(description="Name of the parameter")
    parameter_type: HyperparameterType = Field(description="Type of the parameter")
    min_value: int | float | None = Field(default=None, description="Minimum value")
    max_value: int | float | None = Field(default=None, description="Maximum value")
    allowed_values: list[Any] | None = Field(default=None, description="Allowed categorical values")
    step_size: int | float | None = Field(default=None, description="Step size for discrete values")
    dependencies: list[str] | None = Field(default=None, description="Dependent parameter names")


class HyperparameterConfig(BaseLogillmSettings):
    """
    Complete hyperparameter configuration for LogiLLM v3.

    Combines all hyperparameter categories with change tracking
    and optimization support.
    """

    # Core hyperparameter groups
    model: ModelHyperparameters = Field(
        default_factory=ModelHyperparameters, description="Model-specific hyperparameters"
    )

    optimization: OptimizationHyperparameters = Field(
        default_factory=OptimizationHyperparameters,
        description="Optimization algorithm hyperparameters",
    )

    performance: PerformanceHyperparameters = Field(
        default_factory=PerformanceHyperparameters, description="Performance tuning hyperparameters"
    )

    # Change tracking
    change_history: list[ConfigurationChange] = Field(
        default_factory=list, description="History of configuration changes"
    )

    change_tracking_enabled: bool = Field(
        default=True, description="Enable tracking of configuration changes"
    )

    max_history_length: int = Field(
        default=1000, description="Maximum number of changes to keep in history", ge=1, le=10000
    )

    # Constraints for optimization
    constraints: dict[str, HyperparameterConstraint] = Field(
        default_factory=dict, description="Parameter constraints for optimization"
    )

    def record_change(
        self, field_path: str, old_value: Any, new_value: Any, source: str = "runtime"
    ) -> None:
        """
        Record a configuration change in the history.

        Args:
            field_path: Dot-separated path to the changed field
            old_value: Previous value
            new_value: New value
            source: Source of the change
        """
        if not self.change_tracking_enabled:
            return

        change = ConfigurationChange(
            field_path=field_path,
            old_value=old_value,
            new_value=new_value,
            source=source,
            change_id=f"{field_path}_{datetime.now(timezone.utc).isoformat()}",
        )

        self.change_history.append(change)

        # Trim history if needed
        if len(self.change_history) > self.max_history_length:
            self.change_history = self.change_history[-self.max_history_length :]

    def get_parameter_value(self, field_path: str) -> Any:
        """
        Get the value of a parameter by its dot-separated path.

        Args:
            field_path: Dot-separated path to the parameter

        Returns:
            The parameter value

        Raises:
            KeyError: If the parameter path doesn't exist
        """
        obj = self
        for part in field_path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                raise KeyError(f"Parameter path '{field_path}' not found")
        return obj

    def set_parameter_value(self, field_path: str, value: Any, source: str = "runtime") -> None:
        """
        Set the value of a parameter by its dot-separated path.

        Args:
            field_path: Dot-separated path to the parameter
            value: New value to set
            source: Source of the change

        Raises:
            KeyError: If the parameter path doesn't exist
            ValueError: If the value is invalid
        """
        parts = field_path.split(".")
        obj = self

        # Navigate to the parent object
        for part in parts[:-1]:
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                raise KeyError(f"Parameter path '{field_path}' not found")

        # Get old value and set new value
        final_attr = parts[-1]
        if hasattr(obj, final_attr):
            old_value = getattr(obj, final_attr)
            setattr(obj, final_attr, value)
            self.record_change(field_path, old_value, value, source)
        else:
            raise KeyError(f"Parameter '{final_attr}' not found in path '{field_path}'")

    def to_optimization_dict(self) -> dict[str, Any]:
        """
        Convert hyperparameters to a flat dictionary for optimization.

        Returns:
            Dictionary with dot-separated keys and parameter values
        """
        result = {}

        def flatten_dict(obj: Any, prefix: str = "") -> None:
            if isinstance(obj, BaseModel):
                for key, value in obj.model_dump().items():
                    new_key = f"{prefix}.{key}" if prefix else key
                    if isinstance(value, dict):
                        flatten_dict(value, new_key)
                    elif not key.startswith("_") and key not in ["change_history", "constraints"]:
                        result[new_key] = value

        flatten_dict(self.model, "model")
        flatten_dict(self.optimization, "optimization")
        flatten_dict(self.performance, "performance")

        return result
