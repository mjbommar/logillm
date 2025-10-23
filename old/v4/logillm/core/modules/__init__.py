"""
LogiLLM v3 Core Modules

Foundational modules that provide core capabilities for LogiLLM v3:
- Explain: Step-by-step reasoning and explanation
- Retry: Intelligent error handling and backoff
- Refine: Iterative improvement through feedback
- Learn: Example-based learning and adaptation
- Act: Tool integration and action execution

Each module can be used independently or composed together for complex workflows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from .act import Act, ActConfig, ActionPlan, ActionResult, Tool

# Import base classes and types
from .base import BaseModule, ConfigurableModule

# Import individual modules
from .explain import Explain, ExplainConfig, ExplanationStep
from .learn import Example, Learn, LearnConfig, LearningSession
from .refine import Refine, RefineConfig, RefinementIteration
from .retry import Retry, RetryAttempt, RetryConfig
from .types import (
    ActionType,
    BackoffStrategy,
    DetailLevel,
    ExampleSelectionStrategy,
    Executable,
    ExecutionContext,
    # Protocols
    Explainable,
    Learnable,
    # Enums
    ModuleCapability,
    ModuleConfig,
    ModuleMetadata,
    ModuleProtocol,
    # Core types
    ModuleResult,
    QualityMetric,
    Refinable,
    Retryable,
)

# Import utilities
from .utils import (
    ModuleComposer,
    ModuleRegistry,
    batch_execute,
    create_reasoning_pipeline,
    create_standard_pipeline,
    execute_with_timeout,
    registry,
)

# Type checking imports for better IDE support
if TYPE_CHECKING:
    # These are already imported above, but this helps with type hinting
    pass


# Auto-register modules when they're available
def _register_modules() -> None:
    """Register available modules with the global registry."""
    registry.register("explain", Explain)
    registry.register("retry", Retry)
    registry.register("refine", Refine)
    registry.register("learn", Learn)
    registry.register("act", Act)
    try:
        from .best_of_n import BestOfN  # type: ignore

        registry.register("best_of_n", BestOfN)  # type: ignore[arg-type]
    except Exception:
        # Optional module may fail to import during partial installs
        pass


# Register modules on import
_register_modules()


# Convenience functions for quick access
def explain(config: dict | None = None) -> Explain | None:
    """Create an Explain module instance."""
    instance = registry.create_instance("explain", config)
    return instance if isinstance(instance, Explain) else None


def retry(config: dict | None = None) -> Retry | None:
    """Create a Retry module instance."""
    instance = registry.create_instance("retry", config)
    return instance if isinstance(instance, Retry) else None


def refine(config: dict | None = None) -> Refine | None:
    """Create a Refine module instance."""
    instance = registry.create_instance("refine", config)
    return instance if isinstance(instance, Refine) else None


def learn(config: dict | None = None) -> Learn | None:
    """Create a Learn module instance."""
    instance = registry.create_instance("learn", config)
    return instance if isinstance(instance, Learn) else None


def act(config: dict | None = None) -> Act | None:
    """Create an Act module instance."""
    instance = registry.create_instance("act", config)
    return instance if isinstance(instance, Act) else None


def available_modules() -> list[str]:
    """Get list of available module names."""
    return registry.list_modules()


def modules_with_capability(capability: ModuleCapability) -> list[str]:
    """Get modules that provide a specific capability."""
    return registry.get_modules_by_capability(capability)


__all__ = [
    # Base classes
    "BaseModule",
    "ConfigurableModule",
    # Core types
    "ModuleResult",
    "ModuleConfig",
    "ExecutionContext",
    "ModuleMetadata",
    # Enums
    "ModuleCapability",
    "DetailLevel",
    "BackoffStrategy",
    "QualityMetric",
    "ExampleSelectionStrategy",
    "ActionType",
    # Protocols
    "Explainable",
    "Retryable",
    "Refinable",
    "Learnable",
    "Executable",
    "ModuleProtocol",
    # Utilities
    "ModuleComposer",
    "ModuleRegistry",
    "registry",
    "create_standard_pipeline",
    "create_reasoning_pipeline",
    "execute_with_timeout",
    "batch_execute",
    # Module classes (may be None if not implemented)
    "Explain",
    "ExplainConfig",
    "ExplanationStep",
    "Retry",
    "RetryConfig",
    "RetryAttempt",
    "Refine",
    "RefineConfig",
    "RefinementIteration",
    "Learn",
    "LearnConfig",
    "Example",
    "LearningSession",
    "Act",
    "ActConfig",
    "Tool",
    "ActionResult",
    "ActionPlan",
    # Optional wrappers
    "BestOfN",
    # Convenience functions
    "explain",
    "retry",
    "refine",
    "learn",
    "act",
    "available_modules",
    "modules_with_capability",
]
