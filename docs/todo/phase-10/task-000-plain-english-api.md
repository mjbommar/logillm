# Task 000: Plain English Optimizer API (Primary Interface)

## Goal
Implement the primary user-facing optimizer API with clear, intuitive plain English names that users will actually import and use.

## Acceptance Criteria
- All plain English optimizers implemented and working
- Clean public API in `logillm/optimizers/__init__.py`
- Each optimizer has sensible defaults that "just work"
- Research algorithms available but clearly marked as advanced
- Integration tests for each plain English optimizer
- Documentation emphasizes plain English API first

## Implementation Files

### Primary API (User-Facing)
```python
# logillm/optimizers/__init__.py
from .prompt_optimizer import PromptOptimizer
from .example_optimizer import ExampleOptimizer
from .hyperparameter_optimizer import HyperparameterOptimizer
from .model_optimizer import ModelOptimizer
from .format_optimizer import FormatOptimizer
from .cost_optimizer import CostOptimizer
from .hybrid_optimizer import HybridOptimizer
from .quickstart import optimize  # One-liner

# Advanced (secondary)
from .algorithms import SIMBA, MIPROv2, COPRO, AVATAR
```

### Implementation Priority
1. **PromptOptimizer** - Wraps prompt/instruction optimization strategies
2. **ExampleOptimizer** - Wraps example selection strategies (bootstrap, knn, etc.)
3. **HyperparameterOptimizer** - Wraps parameter tuning (temperature, top_p, etc.)
4. **ModelOptimizer** - Provider/model selection
5. **HybridOptimizer** - Combines multiple optimizers
6. **optimize()** - One-line convenience function with smart defaults

## Design Requirements

### PromptOptimizer
```python
class PromptOptimizer:
    """Optimize prompts and instructions."""

    def __init__(self,
                 strategy="reflective",  # or "mutation", "families"
                 families=["clarity", "reasoning", "conciseness"],
                 n_trials=10):
        ...

    async def optimize(self, module, dataset, **kwargs):
        # Internally uses strategies/prompt/*
        ...
```

### ExampleOptimizer
```python
class ExampleOptimizer:
    """Select and optimize few-shot examples."""

    def __init__(self,
                 n_examples=5,
                 strategy="bootstrap",  # or "knn", "active", "diverse"
                 selection_metric="similarity"):
        ...

    async def optimize(self, module, dataset, **kwargs):
        # Internally uses strategies/examples/*
        ...
```

### HyperparameterOptimizer
```python
class HyperparameterOptimizer:
    """Tune model hyperparameters."""

    def __init__(self,
                 parameters=["temperature", "top_p"],
                 search="bayesian",  # or "grid", "random"
                 n_trials=20):
        ...

    async def optimize(self, module, dataset, **kwargs):
        # Internally uses strategies/parameters/* and search/*
        ...
```

### HybridOptimizer
```python
class HybridOptimizer:
    """Optimize everything simultaneously."""

    def __init__(self,
                 optimize_prompts=True,
                 optimize_examples=True,
                 optimize_hyperparameters=True,
                 optimize_model=False):
        ...

    async def optimize(self, module, dataset, **kwargs):
        # Intelligently combines multiple optimization strategies
        ...
```

## Testing Requirements

```python
# tests/test_optimizers/test_plain_english_api.py

def test_prompt_optimizer():
    """Test basic prompt optimization."""
    optimizer = PromptOptimizer()
    result = await optimizer.optimize(classifier, dataset)
    assert result.best_trial.score > baseline_score

def test_example_optimizer():
    """Test example selection."""
    optimizer = ExampleOptimizer(n_examples=3)
    result = await optimizer.optimize(classifier, dataset)
    assert len(result.signature.examples) == 3

def test_hyperparameter_optimizer():
    """Test hyperparameter tuning."""
    optimizer = HyperparameterOptimizer(parameters=["temperature"])
    result = await optimizer.optimize(classifier, dataset)
    assert 0.0 <= result.config.temperature <= 2.0

def test_hybrid_optimizer():
    """Test simultaneous optimization."""
    optimizer = HybridOptimizer()
    result = await optimizer.optimize(classifier, dataset)
    # Should improve multiple aspects
    assert result.mutations  # Has multiple types of mutations
```

## Documentation Requirements

Update all examples and documentation to use plain English API as primary:

```python
# GOOD - Primary examples
from logillm.optimizers import PromptOptimizer
optimizer = PromptOptimizer()

# SECONDARY - Advanced users only
from logillm.optimizers.algorithms import MIPROv2
optimizer = MIPROv2()
```

## References
- docs/design/10-optimizers.md §Primary API: Plain English Optimizers
- .claude/modules/context/logillm-design-north-star.md §Plain English API Philosophy