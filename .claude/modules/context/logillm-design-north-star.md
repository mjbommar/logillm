---
id: logillm-design-north-star
name: LogiLLM Design North Star
priority: 95
active: true
---

# LogiLLM Design North Star

## Core Philosophy

**Simple cases should be simple, complex cases should be possible.**

## API Design Principles

The LogiLLM v5 API prioritizes developer experience through progressive complexity:

### Start Simple
```python
from logillm import predict

# Simplest possible - just a string
hello = predict("input -> output")
result = hello(input="Hello!")
```

### Add Types When Needed
```python
# Add type hints in the string
typed = predict("text: str -> summary: str, confidence: float")
result = typed(text="Long text...")
```

### Use Classes for Complex Cases
```python
from logillm import Signature, Input, Output

class ComplexSignature(Signature):
    text: str = Input(description="Input text")
    summary: str = Output(description="Generated summary")
    confidence: float = Output(ge=0, le=1)
```

### Execution Model
- **Sync by default**: `predict()` - Simple and intuitive
- **Async when explicit**: `predict.acall()` - When you need it
- **Streaming available**: `predict.stream()` - For real-time needs

### Foundation
Built on production-ready foundations:
- **Pydantic v2**: Type safety and validation
- **pydantic-ai**: Production execution engine
- **Progressive enhancement**: Start simple, grow as needed

## Optimization Philosophy

**Start with what works, optimize what matters.**

### Optimization Progression

#### 1. Quickstart - One Line
```python
from logillm import optimize

# Simplest possible - auto-optimize everything
classifier = predict("text -> category")
optimized = await optimize(classifier, training_data)
# Automatically optimizes: prompts, examples, hyperparameters
```

#### 2. Single Aspect Optimization
```python
from logillm.optimizers import (
    PromptOptimizer,
    ExampleOptimizer,
    HyperparameterOptimizer,
    ModelOptimizer
)

# Optimize just the prompt/instructions
prompt_opt = PromptOptimizer()
optimized = await prompt_opt.optimize(classifier, training_data)

# Or optimize just the examples
example_opt = ExampleOptimizer(n_examples=5)
optimized = await example_opt.optimize(classifier, training_data)

# Or optimize just hyperparameters
param_opt = HyperparameterOptimizer(parameters=["temperature", "top_p"])
optimized = await param_opt.optimize(classifier, training_data)

# Or find the best model/provider
model_opt = ModelOptimizer(providers=["anthropic", "openai"])
optimized = await model_opt.optimize(classifier, training_data)
```

#### 3. Pipeline Composition
```python
from logillm.optimizers import Pipeline, ExampleOptimizer, PromptOptimizer

# Compose multiple optimizers in sequence
pipeline = Pipeline([
    ExampleOptimizer(n_examples=5),          # First: find best examples
    PromptOptimizer(strategy="reflective"),  # Then: improve prompts
    HyperparameterOptimizer(),              # Finally: tune parameters
])
optimized = await pipeline.optimize(classifier, training_data)
```

#### 4. Hybrid Optimization
```python
from logillm.optimizers import HybridOptimizer

# Optimize everything simultaneously
optimizer = HybridOptimizer()  # Smart defaults
result = await optimizer.optimize(classifier, training_data)

# Or with specific control
optimizer = HybridOptimizer(
    optimize_prompts=True,
    optimize_examples=True,
    optimize_hyperparameters=True,
    optimize_model=True  # Even pick the best model!
)
result = await optimizer.optimize(classifier, training_data)
print(f"Best config: {result.best_trial.config}")
print(f"Improvement: {result.best_trial.metrics}")
```

#### 5. Advanced: Research Algorithms
```python
from logillm.optimizers.algorithms import MIPROv2, SIMBA

# Use specific research algorithms when needed
optimizer = MIPROv2(
    n_trials=30,
    budget={"max_cost": 5.0},
    objective="maximize:f1_score"
)
optimized = await optimizer.optimize(classifier, training_data)
```

### Plain English API Philosophy

The optimizer API prioritizes clarity:
- **PromptOptimizer** - Optimize instructions and prompts
- **ExampleOptimizer** - Select and optimize few-shot examples
- **HyperparameterOptimizer** - Tune temperature, top_p, etc.
- **ModelOptimizer** - Choose the best model/provider
- **FormatOptimizer** - Pick optimal output format (JSON, Markdown, etc.)
- **CostOptimizer** - Balance performance vs cost
- **HybridOptimizer** - Optimize everything together

Research algorithms (SIMBA, MIPROv2, COPRO) are available under `optimizers.algorithms` for advanced users.

### Cost-Aware Optimization
```python
# Set budget constraints
optimized = await optimize(
    classifier,
    training_data,
    budget={"max_cost": 1.0, "max_time": 300}
)

# Or use dedicated cost optimizer
from logillm.optimizers import CostOptimizer

cost_opt = CostOptimizer(max_cost=1.0, alpha=0.1)  # Balance accuracy vs cost
optimized = await cost_opt.optimize(classifier, training_data)
```

### Reproducible Recipes
```python
# Save optimization recipe
result = await optimize(classifier, training_data)
result.save_recipe("my_optimization.json")

# Replay on new data
from logillm.optimizers import Recipe

recipe = Recipe.load("my_optimization.json")
new_optimized = await recipe.apply(new_classifier, new_data)
```

### Key Features
- **Zero dependencies**: Core algorithms without heavy ML libraries
- **Privacy-aware**: Automatic PII masking in logs
- **Observable**: Every trial tracked with structured events
- **Production-ready**: Budget control, error recovery, reproducibility