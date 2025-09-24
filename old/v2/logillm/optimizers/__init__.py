"""Atomic, composable optimizer subsystem for LogiLLM.

This package contains small, focused optimizers and utilities that compose into
clear workflows for tuning parameters, prompts, and few‑shot demonstrations.

Public surface is intentionally small; import concrete classes directly from
their modules.
Example:
    from logillm.optimizers.parameters.parameter_tuner import (
        RandomParameterTuner,
    )
"""

from .base import (
    Aggregator,
    AggregatorType,
    Constraint,
    ConstraintType,
    DemoMutation,
    Evaluator,
    MetricDirection,
    Mutation,
    OptimizationResult,
    ParameterMutation,
    PromptMutation,
    ReliabilityMode,
    Trial,
    TrialResult,
)
from .budget import Budget

__all__ = [
    "Aggregator",
    "AggregatorType",
    "Budget",
    "Constraint",
    "ConstraintType",
    "Evaluator",
    "MetricDirection",
    "Mutation",
    "OptimizationResult",
    "ParameterMutation",
    "PromptMutation",
    "DemoMutation",
    "ReliabilityMode",
    "Trial",
    "TrialResult",
]
