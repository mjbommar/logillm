"""
LogiLLM v3 Core Module

This module contains the core types, protocols, and abstractions for LogiLLM v3,
designed for integration with pydantic-ai while maintaining LogiLLM's unique features.
"""

from .protocols import (
    AdapterCompatible,
    Batchable,
    # Runtime protocols
    ExecutableComponent,
    Optimizable,
    ProviderCompatible,
    Serializable,
    SignatureCompatible,
)
from .types import (
    AdapterFormat,
    AgentType,
    Configuration,
    ExecutionMode,
    ExecutionTrace,
    FieldSpec,
    # Core enums
    FieldType,
    # Type aliases
    FieldValue,
    Metadata,
    ModelInfo,
    ModuleState,
    MutationKind,
    OptimizationStrategy,
    # Core data classes
    Prediction,
    ProviderType,
    SignatureInfo,
    # Type variables
    T,
    Usage,
)

__all__ = [
    # Type aliases
    "FieldValue",
    "Configuration",
    "Metadata",
    # Core enums
    "FieldType",
    "ModuleState",
    "OptimizationStrategy",
    "MutationKind",
    "ProviderType",
    "AdapterFormat",
    "ExecutionMode",
    # Core data classes
    "Prediction",
    "Usage",
    "ExecutionTrace",
    "ModelInfo",
    "FieldSpec",
    "SignatureInfo",
    # Type variables
    "T",
    "AgentType",
    # Runtime protocols
    "ExecutableComponent",
    "Optimizable",
    "Serializable",
    "Batchable",
    "SignatureCompatible",
    "AdapterCompatible",
    "ProviderCompatible",
]
