"""
LogiLLM v3 Optimizers (minimal scaffolding)

This package provides a minimal, production-friendly foundation for optimizers
with clear observability. It focuses on prompt instruction mutation for simple
classification tasks to start, and will expand to parameter tuning and
bootstrapping in subsequent iterations.
"""

from .compose import CoOptimizeConfig, CoOptimizer
from .observability import (
    Mutation,
    OptimizationEvent,
    OptimizationEventType,
    OptimizationJSONLWriter,
    TrialCard,
    make_change_adapter_format,
    make_change_examples,
    make_change_hyperparameters,
    make_change_prompt_instructions,
    make_change_provider_model,
)
from .pipelines.fewshot import evaluate_with_demos, evaluate_with_knn_demos
from .pipelines.hparam_search import search_bayesian, search_grid, search_lhs
from .prompt import (
    BootstrappedPromptOptimizer,
    BootstrappingConfig,
    PromptInstructionOptimizer,
    PromptOptimizationConfig,
)
from .recipes import CostAwareModelSelector, ExampleFirstTuner, FriendlyPromptTuner
from .reflective import ReflectiveOptimizer
from .search.bayesian import SimpleBayesianSearch
from .search.lhs import LatinHypercubeSearch
from .simple import (
    AdapterOptimizer,
    ExampleOptimizer,
    HyperparameterOptimizer,
    InstructionOptimizer,
    ModelOptimizer,
    Objective,
    OptimizeResult,
)

__all__ = [
    # Observability
    "OptimizationEvent",
    "OptimizationEventType",
    "Mutation",
    "TrialCard",
    "OptimizationJSONLWriter",
    "make_change_provider_model",
    "make_change_adapter_format",
    "make_change_hyperparameters",
    "make_change_prompt_instructions",
    "make_change_examples",
    # Optimizers
    "PromptInstructionOptimizer",
    "PromptOptimizationConfig",
    "BootstrappedPromptOptimizer",
    "BootstrappingConfig",
    # Search
    "LatinHypercubeSearch",
    "SimpleBayesianSearch",
    "ReflectiveOptimizer",
    # Pipelines
    "search_grid",
    "search_lhs",
    "search_bayesian",
    "evaluate_with_demos",
    "evaluate_with_knn_demos",
    # Simple single-knob optimizers
    "Objective",
    "OptimizeResult",
    "ExampleOptimizer",
    "InstructionOptimizer",
    "HyperparameterOptimizer",
    "AdapterOptimizer",
    "ModelOptimizer",
    # Co-optimization
    "CoOptimizeConfig",
    "CoOptimizer",
    # Recipes
    "FriendlyPromptTuner",
    "ExampleFirstTuner",
    "CostAwareModelSelector",
]
