"""
LogiLLM v3 Core Modules - Shared Types

Common types and protocols used across all LogiLLM v3 foundational modules.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Protocol, Union

from pydantic import BaseModel, ConfigDict, Field

if sys.version_info >= (3, 10):
    from typing import TypeAlias
else:
    from typing_extensions import TypeAlias


# Core type aliases
ModuleName: TypeAlias = str
SessionId: TypeAlias = str
UserId: TypeAlias = str
ConfigValue: TypeAlias = Union[str, int, float, bool, list[Any], dict[str, Any], None]


class ModuleCapability(str, Enum):
    """Standard module capabilities."""

    REASONING = "reasoning"
    EXPLANATION = "explanation"
    ERROR_HANDLING = "error_handling"
    IMPROVEMENT = "improvement"
    LEARNING = "learning"
    EXECUTION = "execution"
    TOOL_INTEGRATION = "tool_integration"
    FEEDBACK_PROCESSING = "feedback_processing"


class DetailLevel(str, Enum):
    """Levels of detail for explanations and outputs."""

    BASIC = "basic"
    MEDIUM = "medium"
    DETAILED = "detailed"


class BackoffStrategy(str, Enum):
    """Backoff strategies for retry mechanisms."""

    EXPONENTIAL = "exponential"
    LINEAR = "linear"
    FIXED = "fixed"


class QualityMetric(str, Enum):
    """Quality metrics for refinement and assessment."""

    ACCURACY = "accuracy"
    CLARITY = "clarity"
    COMPLETENESS = "completeness"
    RELEVANCE = "relevance"
    COHERENCE = "coherence"
    CREATIVITY = "creativity"
    ENGAGEMENT = "engagement"
    FLOW = "flow"


class ExampleSelectionStrategy(str, Enum):
    """Strategies for selecting learning examples."""

    RANDOM = "random"
    DIVERSE = "diverse"
    RECENT = "recent"
    HIGH_CONFIDENCE = "high_confidence"
    LOW_CONFIDENCE = "low_confidence"
    SIMILARITY_BASED = "similarity_based"


class ActionType(str, Enum):
    """Types of actions that can be executed."""

    API_CALL = "api_call"
    FILE_OPERATION = "file_operation"
    DATA_PROCESSING = "data_processing"
    EXTERNAL_COMMAND = "external_command"
    WEB_SCRAPING = "web_scraping"
    DATABASE_OPERATION = "database_operation"


class ModuleResult(BaseModel):
    """Standard result format for all modules."""

    success: bool = Field(description="Whether the module execution succeeded")
    data: Any = Field(description="Module output data")
    error: str | None = Field(default=None, description="Error message if execution failed")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata about execution"
    )
    execution_time: float | None = Field(default=None, description="Execution time in seconds")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Timestamp of execution"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ModuleConfig(BaseModel):
    """Base configuration for modules."""

    enabled: bool = Field(default=True, description="Whether the module is enabled")
    debug: bool = Field(default=False, description="Enable debug mode")
    timeout: float = Field(default=30.0, description="Default timeout in seconds")
    max_concurrent: int = Field(default=1, description="Maximum concurrent operations")

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ExecutionContext(BaseModel):
    """Context for module execution."""

    session_id: SessionId = Field(description="Unique session identifier")
    user_id: UserId | None = Field(default=None, description="User identifier")
    environment: str = Field(default="default", description="Execution environment")
    parameters: dict[str, Any] = Field(default_factory=dict, description="Execution parameters")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Context metadata")
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Execution start time"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ModuleMetadata(BaseModel):
    """Metadata for a module."""

    name: ModuleName = Field(description="Module name")
    version: str = Field(description="Module version")
    description: str = Field(description="Module description")
    dependencies: list[ModuleName] = Field(default_factory=list, description="Module dependencies")
    capabilities: list[ModuleCapability] = Field(
        default_factory=list, description="Module capabilities"
    )
    author: str | None = Field(default=None, description="Module author")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Creation timestamp"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)


# Protocol definitions
class Explainable(Protocol):
    """Protocol for objects that can be explained."""

    def get_explanation_context(self) -> dict[str, Any]:
        """Return context needed for explanation."""
        ...


class Retryable(Protocol):
    """Protocol for operations that can be retried."""

    async def execute(self) -> Any:
        """Execute the operation."""
        ...

    def is_retryable_error(self, error: Exception) -> bool:
        """Check if error is retryable."""
        ...


class Refinable(Protocol):
    """Protocol for objects that can be refined."""

    def get_content(self) -> str:
        """Get content for refinement."""
        ...

    def apply_refinement(self, refined_content: str) -> None:
        """Apply refined content."""
        ...


class Learnable(Protocol):
    """Protocol for objects that can learn from examples."""

    def extract_features(self, input_data: dict[str, Any]) -> dict[str, float]:
        """Extract features from input data."""
        ...

    def calculate_similarity(
        self, features1: dict[str, float], features2: dict[str, float]
    ) -> float:
        """Calculate similarity between feature sets."""
        ...


class Executable(Protocol):
    """Protocol for executable objects."""

    async def execute(self, parameters: dict[str, Any]) -> Any:
        """Execute the action."""
        ...

    def validate_parameters(self, parameters: dict[str, Any]) -> bool:
        """Validate action parameters."""
        ...


class ModuleProtocol(Protocol):
    """Core protocol that all modules must implement."""

    def get_capabilities(self) -> list[ModuleCapability]:
        """Return list of module capabilities."""
        ...

    def initialize(self, context: ExecutionContext | None = None) -> None:
        """Initialize the module with context."""
        ...

    def get_status(self) -> dict[str, Any]:
        """Get current module status."""
        ...


# Callback and event types
CallbackFunction: TypeAlias = Callable[[ModuleResult], None]
AsyncCallbackFunction: TypeAlias = Callable[[ModuleResult], Any]  # Can be coroutine
EventHandler: TypeAlias = Callable[[str, dict[str, Any]], None]


__all__ = [
    # Type aliases
    "ModuleName",
    "SessionId",
    "UserId",
    "ConfigValue",
    "CallbackFunction",
    "AsyncCallbackFunction",
    "EventHandler",
    # Enums
    "ModuleCapability",
    "DetailLevel",
    "BackoffStrategy",
    "QualityMetric",
    "ExampleSelectionStrategy",
    "ActionType",
    # Models
    "ModuleResult",
    "ModuleConfig",
    "ExecutionContext",
    "ModuleMetadata",
    # Protocols
    "Explainable",
    "Retryable",
    "Refinable",
    "Learnable",
    "Executable",
    "ModuleProtocol",
]
