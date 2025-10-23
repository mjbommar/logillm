# DSPy Comparison

LogiLLM builds on the same insight — program LLMs, don't prompt them — but emphasizes production‑grade engineering, strong typing, and broader optimization.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Highlights
- Zero core dependencies: Core installs without third‑party packages. Add providers (OpenAI) via extras.
- Explicit, modular architecture: Signatures → Adapters → Modules → Providers. No metaclass magic.
- Fully typed: Inputs/outputs carry Python types (including lists/dicts). Validation ensures consistent shapes.
- Hyperparameters too: Not just prompt text — tune temperature, top_p, etc. Compose prompt and parameter tuners (and reflective) through pipelines for “hybrid” behavior.
- Async and observable: End‑to‑end `async` support, retries, debug capture, JSONL logging.

## Feature overview

| Capability | DSPy | LogiLLM |
|------------|------|---------|
| Core dependencies | Heavy | Zero in core |
| Prompt optimization | Yes | Yes |
| Hyperparameter optimization | Limited | Yes (parameter tuners) |
| Pipelines/composition | Partial | Sequential, iterative, branching |
| Typing | Partial | Extensive (fields, signatures, adapters) |
| Async support | Partial | First‑class |
| Observability | Varies | Debug traces, JSONL logging |

## Hybrid via composition (example)
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.optimizers.parameters.parameter_tuner import BayesianParameterTuner
from logillm.optimizers.prompt.prompt_template_tuner import PromptTemplateTuner
from logillm.optimizers.pipelines.core import SequentialOptimizationPipeline
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection


# Simple accuracy scorer over a categorical field
def accuracy_scorer(*, y_pred, y_true, item):
    # y_pred/y_true are dicts; compare the 'category' field
    return 1.0 if (y_pred or {}).get("category") == (y_true or {}).get("category") else 0.0


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # Module to optimize
    classifier = Predict("text -> category: str")

    # Tiny labeled dataset
    dataset = [
        {"inputs": {"text": "Please help with billing"}, "outputs": {"category": "billing"}},
        {"inputs": {"text": "My internet is down"}, "outputs": {"category": "technical"}},
    ]

    # Objective: maximize accuracy
    objective = Objective(
        metrics=[
            MetricSpec(
                name="accuracy",
                direction=MetricDirection.MAXIMIZE,
                scorer=accuracy_scorer,
                aggregator=lambda vals: sum(vals) / max(1, len(vals)),
            )
        ]
    )

    # Compose template + hyperparameter tuning
    prompt_stage = PromptTemplateTuner(
        catalog=[
            "Classify the support ticket category.",
            "You are a classifier. Return ONLY the category.",
        ]
    )
    param_stage = BayesianParameterTuner(
        space={"temperature": (0.0, 1.2), "top_p": (0.5, 1.0)},
        n_warmup=4,
        n_candidates=40,
    )

    pipeline = SequentialOptimizationPipeline([prompt_stage, param_stage])

    # Budget and run
    from logillm.optimizers.budget.types import Budget

    result = pipeline.run(
        module=classifier,
        dataset=dataset,
        objective=objective,
        budget=Budget(max_trials=10, patience=3),
        max_trials=10,
    )

    best = result.optimized_module
    print("Best fitness:", result.best_fitness)
    # Use the optimized module
    out = await best(text="I need help with my invoice")
    print(out.category)


if __name__ == "__main__":
    asyncio.run(main())
```

## Tips

💡 **Tip:** You don't need a single monolithic "hybrid optimizer" — compose stages that suit your problem.

💡 **Tip:** Keep datasets small while prototyping; expand and add metrics as you scale.

## Examples

- `examples/foundations/03_dspy_comparison_hybrid.py`

## Next Steps

- Read [Structure](./03_structure.md) to understand the overall architecture

## Links

- Previous: [Philosophy](./01_philosophy.md)
- Next: [Structure](./03_structure.md)
