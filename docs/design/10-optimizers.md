# LogiLLM Optimizer Architecture

## Overview

This document outlines the modular, composable architecture for LogiLLM's optimization system. The design synthesizes patterns from DSPy's teleprompt system, LogiLLM v2-v4's evolution, and Pydantic-AI's evaluation framework to create a production-ready optimization framework that balances simplicity with power.

## Core Principles

1. **Plain English API**: Primary interface uses clear, descriptive names (PromptOptimizer, ExampleOptimizer)
2. **Single Responsibility**: Each optimizer focuses on one aspect (prompts, examples, hyperparameters)
3. **Composability**: Optimizers can be combined through pipelines and orchestrators
4. **Observability**: All optimization events are tracked through a unified event system
5. **Progressive Enhancement**: Start simple, add complexity as needed
6. **Type Safety**: Full type hints with generics for compile-time safety
7. **Async First**: All optimizers are async for better performance
8. **Zero Dependencies**: Core algorithms implemented without heavy ML libraries

## Primary API: Plain English Optimizers

The primary user interface consists of intuitive, plain English optimizer classes:

```python
from logillm.optimizers import (
    # Core optimizers - what users import
    PromptOptimizer,         # Optimize instructions and prompts
    ExampleOptimizer,        # Select and optimize few-shot examples
    HyperparameterOptimizer, # Tune temperature, top_p, max_tokens, etc.
    ModelOptimizer,          # Choose the best model/provider
    FormatOptimizer,         # Pick optimal output format (JSON, Markdown, etc.)
    CostOptimizer,           # Balance performance vs cost
    HybridOptimizer,         # Optimize everything simultaneously

    # Composition tools
    Pipeline,                # Compose optimizers sequentially

    # Convenience
    optimize,                # One-line optimization with smart defaults
)

# Advanced users can access research algorithms
from logillm.optimizers.algorithms import (
    SIMBA,                   # DSPy's SIMBA algorithm
    MIPROv2,                 # DSPy's MIPROv2 algorithm
    COPRO,                   # DSPy's COPRO algorithm
    AVATAR,                  # DSPy's AVATAR algorithm
)
```

### Example Usage

```python
# Simple: Optimize one aspect
optimizer = PromptOptimizer()
optimized = await optimizer.optimize(module, dataset)

# Intermediate: Compose multiple optimizers
pipeline = Pipeline([
    ExampleOptimizer(n_examples=5),
    PromptOptimizer(strategy="reflective"),
    HyperparameterOptimizer()
])
optimized = await pipeline.optimize(module, dataset)

# Advanced: Full control
optimizer = HybridOptimizer(
    optimize_prompts=True,
    optimize_examples=True,
    optimize_hyperparameters=True,
    optimize_model=True
)
result = await optimizer.optimize(module, dataset)
```

## Package Organization

```
logillm/optimizers/
├── __init__.py              # Public API exports (plain English optimizers)
├── prompt_optimizer.py      # PromptOptimizer class
├── example_optimizer.py     # ExampleOptimizer class
├── hyperparameter_optimizer.py  # HyperparameterOptimizer class
├── model_optimizer.py       # ModelOptimizer class
├── format_optimizer.py      # FormatOptimizer class
├── cost_optimizer.py        # CostOptimizer class
├── hybrid_optimizer.py      # HybridOptimizer class
├── quickstart.py           # optimize() convenience function
│
├── base/                    # Core abstractions and protocols
│   ├── __init__.py
│   ├── optimizer.py         # BaseOptimizer[ConfigT, ResultT] protocol
│   ├── objective.py         # Single and multi-objective functions
│   ├── pareto.py          # Pareto frontier tracking
│   ├── trial.py            # Trial data structures (with isolation)
│   ├── mutation.py         # Mutation types (prompt, params, examples)
│   └── events.py           # OptimizationEvent system
│
├── strategies/             # Individual optimization strategies
│   ├── __init__.py
│   ├── prompt/             # Prompt optimization
│   │   ├── instruction.py  # Instruction mutation (v4 pattern)
│   │   ├── cot.py         # Chain-of-thought optimization
│   │   ├── format.py       # Output format optimization
│   │   └── reflective.py   # LLM-powered self-improvement
│   ├── examples/           # Example selection and generation
│   │   ├── bootstrap.py    # Bootstrap few-shot learning (DSPy)
│   │   ├── knn.py         # K-nearest neighbor selection
│   │   ├── active.py       # Active learning selection
│   │   └── grounded.py     # Grounded example generation (MIPROv2)
│   ├── parameters/         # Hyperparameter tuning
│   │   ├── temperature.py  # Temperature optimization
│   │   ├── sampling.py     # Top-p, top-k optimization
│   │   └── adaptive.py     # Adaptive parameter tuning
│   └── ensemble/           # Model and provider optimization
│       ├── model.py        # Model selection (cost-aware)
│       ├── provider.py     # Provider selection and failover
│       └── routing.py      # Dynamic routing strategies
│
├── compose/                # Composition and orchestration
│   ├── __init__.py
│   ├── pipeline.py         # Sequential/parallel pipelines (v4)
│   ├── cooptimizer.py     # Multi-objective co-optimization (v4)
│   ├── adaptive.py         # Adaptive optimization strategies
│   └── meta.py            # Meta-learning optimizers
│
├── algorithms/             # Advanced: Research algorithms (secondary API)
│   ├── __init__.py
│   ├── simba.py           # SIMBA implementation (DSPy)
│   ├── mipro.py           # MIPROv2 implementation (DSPy)
│   ├── copro.py           # COPRO implementation (DSPy)
│   ├── avatar.py          # AVATAR implementation (DSPy)
│   ├── reflective.py      # Reflective optimization (v2/v4)
│   ├── bootstrap.py       # Bootstrap Few-Shot (DSPy)
│   ├── gepa.py            # GEPA implementation (Optional, requires additional deps)
│   └── grpo.py            # GRPO implementation (Optional, requires additional deps)
│
├── search/                 # Search strategies (v4 patterns)
│   ├── __init__.py
│   ├── grid.py            # Grid search
│   ├── random.py          # Random search
│   ├── bayesian.py        # Bayesian optimization (zero-dependency)
│   ├── evolutionary.py    # Genetic algorithms
│   └── lhs.py             # Latin hypercube sampling
│
├── evaluate/               # Evaluation framework (Pydantic-AI inspired)
│   ├── __init__.py
│   ├── dataset.py         # Dataset management
│   ├── metrics.py         # Metric definitions
│   ├── scorers.py         # Scoring implementations
│   ├── judges.py          # LLM-as-judge evaluation
│   └── aggregators.py     # Result aggregation strategies
│
├── budget/                 # Resource management (v2/v4)
│   ├── __init__.py
│   ├── controller.py      # Budget enforcement
│   ├── limits.py          # Usage limits (tokens, time, cost)
│   └── early_stopping.py  # Early stopping criteria
│
├── observability/          # Logging and monitoring (v4 excellence)
│   ├── __init__.py
│   ├── events.py          # Event definitions
│   ├── writer.py          # JSONL writer with privacy
│   ├── tracker.py         # Progress tracking
│   ├── callbacks.py       # Event callbacks
│   └── visualizer.py      # Optimization visualization
│
├── persistence/            # Save and load optimized models
│   ├── __init__.py
│   ├── checkpoint.py      # Checkpointing during optimization
│   ├── artifacts.py       # Artifact management
│   ├── replay.py          # Replay optimization runs
│   └── recipes.py         # Recipe generation and replay
│
└── recipes/                # Pre-built optimization recipes (v4)
    ├── __init__.py
    ├── quickstart.py       # Simple, fast optimization
    ├── production.py       # Production-ready optimization
    ├── cost_aware.py       # Cost-optimized strategies
    ├── research.py         # Experimental strategies
    └── example_first.py    # Example-driven optimization
```

## Integration with Existing Architecture

### 1. Configuration Integration (01-configuration.md)

The optimizer system integrates with the configuration manager:

```python
from logillm.config import ConfigManager, HyperparameterConfig

class HyperparamOptimizer(Optimizer[HyperparamConfig, OptimizeResult]):
    def __init__(self, config_manager: ConfigManager):
        self.config_manager = config_manager

    async def optimize(self, ...):
        # Update hyperparameters through config manager
        await self.config_manager.update_hyperparameters(new_params)
```

### 2. Logging Integration (02-logging.md)

Full integration with the structured logging system:

```python
from logillm.logging import configure_logging, get_logger, Event, EventType
from logillm.config import ApplicationConfig

# Configure logging once at startup
configure_logging(config=ApplicationConfig.logging)

class OptimizationLogger:
    def __init__(self):
        self.logger = get_logger("optimization")

    def emit_event(self, event: Event):
        """Emit event through standard logging system."""
        self.logger.emit_event(event)
```

### 3. Exception Handling (03-exception-errors.md)

Uses the exception hierarchy for optimization errors:

```python
from logillm.exceptions import OptimizationError, OperationTimeout

class TrialExecutionError(OptimizationError):
    """Raised when trial execution fails."""

class OptimizationTimeoutError(OperationTimeout):
    """Raised when optimization exceeds time budget."""

    def __init__(self, operation="optimization", timeout=None, **kwargs):
        super().__init__(operation, timeout, **kwargs)
```

### 4. Provider Integration (04-providers.md)

Optimizers work with any provider through the BaseProvider interface:

```python
from logillm.providers import BaseProvider, ProviderRegistry

class ProviderOptimizer:
    async def optimize_provider_selection(
        self,
        registry: ProviderRegistry,
        objective: Objective
    ):
        # Test different providers and select optimal
        for provider_name in registry.list_providers():
            provider = await registry.get_provider(provider_name)
            score = await self.evaluate_provider(provider, objective)
```

### 5. Signature Integration (05-signatures.md)

Signatures are the optimization targets:

```python
from logillm.core.signatures import Signature

class SignatureOptimizer:
    async def optimize(self, signature: type[Signature]):
        # Mutate signature instructions
        signature.instructions = await self.generate_improved_instructions(
            signature.instructions
        )
        # Update examples
        signature.examples = await self.select_optimal_examples()
```

### 6. Agent/Module Integration (06-agents-modules.md)

Optimizers work with agents to tune their behavior:

```python
from logillm.core.agents import Agent

class AgentOptimizer:
    async def optimize_agent(
        self,
        agent: Agent[DepsT, OutputT],
        dataset: Dataset
    ):
        # Optimize agent's signature
        agent.signature = await self.optimize_signature(agent.signature)
        # Tune agent's hyperparameters
        agent.config = await self.optimize_config(agent.config)
```

### 7. Adapter Integration (07.1-adapters-core.md)

Format optimization through adapter selection:

```python
from logillm.core.adapters import AdapterFactory, AdapterFormat

class FormatOptimizer:
    async def optimize_format(self, signature, factory: AdapterFactory):
        # Test different adapters (JSON, Markdown, Chat)
        # Note: XML disabled by default for security unless explicitly enabled
        # See 07.1-adapters-core.md for XML security requirements (defusedxml, no DTD)
        formats_to_test = [AdapterFormat.JSON, AdapterFormat.MARKDOWN, AdapterFormat.CHAT]

        # Only include XML if explicitly enabled and security hardening is in place
        if factory.is_xml_safe():
            formats_to_test.append(AdapterFormat.XML)

        for format in formats_to_test:
            adapter = factory.create(signature, format)
            score = await self.evaluate_format(adapter)
```

### 8. Tool Integration (08-tools.md)

Optimize tool usage in agents:

```python
from logillm.core.tools import ToolRegistry

class ToolOptimizer:
    async def optimize_tool_selection(
        self,
        registry: ToolRegistry,
        task: str
    ):
        # Select optimal tools for task
        tools = await self.select_relevant_tools(registry, task)
```

### 9. Execution Integration (09-core-execution.md)

Optimizers use core execution patterns:

```python
from logillm.core.execution import Predict, parallel_execute

class TrialExecutor:
    async def execute_trials(self, trials: list[Trial]):
        # Use parallel execution for trials
        results = await parallel_execute(
            [self.execute_single_trial(t) for t in trials],
            max_concurrency=10
        )
```

## Class Hierarchy and Composition

### Base Protocol

```python
from typing import Protocol, TypeVar, Generic
from abc import abstractmethod

ConfigT = TypeVar("ConfigT")
ResultT = TypeVar("ResultT")

class Optimizer(Protocol[ConfigT, ResultT]):
    """Base optimizer protocol."""

    @abstractmethod
    async def optimize(
        self,
        config: ConfigT,
        dataset: Dataset,
        objective: Objective,
        budget: Budget | None = None
    ) -> ResultT:
        """Run optimization."""
        ...

    @abstractmethod
    def get_config_space(self) -> ConfigSpace:
        """Return the configuration space."""
        ...
```

### Mutation Types (from v2/v4)

**Note: For detailed proposal generation mechanisms, instruction families, and adaptive strategies, see [10.4-optimizer-proposals.md](10.4-optimizer-proposals.md)**

```python
@dataclass
class Mutation:
    """Base class for all mutations."""
    mutation_id: str
    timestamp: datetime

    def apply(self, target: Any) -> Any:
        """Apply mutation to a COPY of the target."""
        import copy
        # Always work on a deep copy for thread safety
        target_copy = copy.deepcopy(target)
        return self._apply_impl(target_copy)

    @abstractmethod
    def _apply_impl(self, target: Any) -> Any:
        """Implementation of mutation logic."""
        ...

@dataclass
class PromptMutation(Mutation):
    """Instruction/template changes."""
    instructions: str
    family: str  # clarity, reasoning, etc.

    def _apply_impl(self, signature):
        signature.instructions = self.instructions
        return signature

@dataclass
class ExampleMutation(Mutation):
    """Few-shot example changes."""
    examples: list[dict]
    strategy: str  # bootstrap, knn, etc.

    def _apply_impl(self, signature):
        signature.examples = self.examples
        return signature

@dataclass
class ParameterMutation(Mutation):
    """Hyperparameter changes."""
    parameters: dict[str, Any]

    def _apply_impl(self, config):
        for key, value in self.parameters.items():
            setattr(config, key, value)
        return config
```

### Event System (from v4)

```python
@dataclass
class OptimizationEvent:
    """Event wrapper that maps to standard EventType."""
    event_type: EventType  # Use OPTIMIZATION_START/TRIAL/UPDATE/END/ERROR
    timestamp: datetime
    run_id: str
    component: str
    data: dict[str, Any]

    def to_event(self) -> Event:
        """Convert to standard Event for logging system."""
        return Event(
            type=self.event_type,
            timestamp=self.timestamp,
            context_id=self.run_id,
            source=self.component,
            data=self.data,
            metadata={"run_id": self.run_id}
        )
```

### Evaluation Framework (Pydantic-AI inspired)

```python
class Evaluator(Protocol):
    """Base evaluator protocol."""

    async def evaluate(
        self,
        output: Any,
        expected: Any | None = None,
        context: dict | None = None
    ) -> EvaluationResult:
        ...

class LLMJudge(Evaluator):
    """LLM-as-judge evaluation."""

    def __init__(self, rubric: str, provider: BaseProvider):
        self.rubric = rubric
        self.provider = provider

    async def evaluate(self, output, expected=None, context=None):
        # Use LLM to judge quality
        prompt = self.build_judge_prompt(output, expected, self.rubric)
        result = await self.provider.complete(prompt)
        return self.parse_judgment(result)
```

## Named Algorithm Implementations

### SIMBA (DSPy)

```python
class SIMBA(Pipeline):
    """Systematic Inference-Minimizing Bootstrapping Algorithm.

    Reference: DSPy SIMBA implementation
    Strategy: Bootstrap → Instructions → Hyperparameters
    """

    def __init__(self, signature, provider, config=None):
        stages = [
            BootstrapOptimizer(n_examples=config.n_examples),
            InstructionOptimizer(families=["reasoning", "clarity"]),
            HyperparamOptimizer(search="bayesian")
        ]
        super().__init__(stages, config)
```

### MIPROv2 (DSPy)

```python
class MIPROv2(CoOptimizer):
    """Multi-Instruction Proposal Optimization v2.

    Reference: DSPy MIPROv2 implementation
    Strategy: Multi-proposal with grounded generation
    """

    def __init__(self, signature, provider):
        super().__init__({
            "instructions": MultiProposalOptimizer(),
            "examples": GroundedExampleOptimizer(),
            "hyperparams": AdaptiveOptimizer()
        })
```

### CoOptimizer (v4 pattern)

```python
class CoOptimizer:
    """Sequential beam search across optimization dimensions.

    Reference: LogiLLM v4 CoOptimizer
    Strategy: Examples → Instructions → Parameters → Format → Model
    """

    def __init__(self, config: CoOptimizeConfig):
        self.beam_size = config.beam_size
        self.rounds = config.rounds
        self.stages = self._build_stages(config)
```

## Usage Examples

### Simple Usage (Quickstart)

```python
from logillm.optimizers import quickstart

# One-line optimization
optimized = await quickstart.optimize(
    signature=MySignature,
    dataset=my_data,
    metric="accuracy",
)
```

### Intermediate Usage (Pipeline)

```python
from logillm.optimizers import PromptOptimizer, ExampleOptimizer, Pipeline

# Build custom pipeline
pipeline = Pipeline([
    ExampleOptimizer(n_examples=5, strategy="bootstrap"),
    PromptOptimizer(families=["clarity", "reasoning"]),
])

result = await pipeline.run(
    dataset=my_data,
    objective=Objective(metric="f1", alpha_cost=0.1),
    budget=Budget(max_trials=100, max_time=3600)
)
```

### Advanced Usage (Multi-Objective)

```python
from logillm.optimizers.algorithms import MIPROv2
from logillm.optimizers.evaluate import MultiObjective, LLMJudge
from logillm.optimizers.base import Constraint, ParetoFrontier

# Multi-objective optimization with custom metrics
optimizer = MIPROv2(
    objective=MultiObjective(
        metrics=["accuracy", "latency", "cost"],
        weights=[0.5, 0.3, 0.2],
        directions=["maximize", "minimize", "minimize"],
        constraints=[
            Constraint.lte("latency", 100),  # Max 100ms
            Constraint.lte("cost", 0.01),    # Max $0.01 per request
            Constraint.gte("accuracy", 0.8)  # Min 80% accuracy
        ],
        evaluators=[
            AccuracyScorer(),
            LatencyTracker(),
            CostCalculator()
        ],
        pareto_tracking=True  # Track Pareto frontier
    ),
    search_space={
        "temperature": [0.0, 0.3, 0.7, 1.0],
        "max_tokens": [50, 100, 200],
        "top_p": [0.9, 0.95, 1.0]
    }
)

result = await optimizer.optimize(
    dataset=train_data,
    val_dataset=val_data,
    budget=Budget(
        max_trials=100,
        max_cost=10.0,
        early_stopping_patience=5
    )
)

# Access Pareto frontier
pareto_frontier: ParetoFrontier = result.metadata.pareto_frontier
best_trade_offs = pareto_frontier.get_non_dominated_solutions()

# Save optimized configuration
await result.save("optimized_model.json")

# Generate reproducible recipe
recipe = result.to_recipe()
await recipe.save("optimization_recipe.yaml")
```

### Production Usage (with Observability)

```python
from logillm.optimizers.recipes import production
from logillm.optimizers.observability import OptimizationTracker

# Production optimization with full tracking
tracker = OptimizationTracker(
    jsonl_path="logs/optimization.jsonl",
    callbacks=[
        SlackNotifier(),
        MLFlowLogger(),
        TensorBoardWriter()
    ]
)

result = await production.optimize(
    signature=ProductionSignature,
    dataset=production_data,
    tracker=tracker,
    config={
        "use_examples": True,
        "use_instructions": True,
        "use_hyperparams": True,
        "use_model_selection": True,
        "safety_checks": True
    }
)
```

## Key Design Decisions

1. **Protocol-Based**: Use protocols instead of abstract base classes for flexibility
2. **Generic Types**: Use TypeVars for type-safe configuration and results
3. **Async Throughout**: All optimization is async for better resource utilization
4. **Event-Driven**: Comprehensive event system for observability (v4 pattern)
5. **Modular Strategies**: Each strategy is independent and composable
6. **Progressive API**: Simple recipes for beginners, full control for experts
7. **Zero Dependencies**: Core algorithms implemented without heavy ML libraries
8. **Privacy-Aware**: Automatic masking of sensitive data in logs

<!-- Migration content removed: no v4/DSPy backward-compatibility requirement for v5. -->

## Testing Strategy

### Unit Tests
- Test each optimizer independently with mock data
- Verify mutation generation and application
- Test search space exploration
- Validate event generation

### Integration Tests
- Test pipelines with real providers
- Verify composition patterns
- Test budget enforcement
- Validate persistence and replay
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### Performance Tests
- Benchmark optimization speed
- Test concurrent trial execution
- Measure memory usage
- Profile hot paths

## Future Extensions

The modular design allows for easy extension:

1. **New Strategies**: Add to `strategies/` subdirectories
2. **New Algorithms**: Compose existing strategies in `algorithms/`
3. **New Search Methods**: Add to `search/` directory
4. **New Evaluators**: Add to `evaluate/` directory
5. **Custom Recipes**: Add domain-specific recipes
6. **MCP Integration**: Add Model Context Protocol support
7. **Distributed Optimization**: Add multi-node optimization support

## Summary

This architecture provides a clean, maintainable foundation for LogiLLM's optimization capabilities by:
- Learning from DSPy's named algorithms
- Integrating with Pydantic-AI's evaluation patterns
- Providing clear integration points with all other LogiLLM components
