# Migration from DSPy

This guide maps familiar DSPy concepts to LogiLLM and highlights differences.

Key differences
- Zero core dependencies vs heavier stacks.
- Strong typing and signatures everywhere.
- Optimizes hyperparameters too (compose stages via pipelines).
- Async‑first execution and observability (callbacks, JSONL).

Concept map

| DSPy | LogiLLM |
|------|---------|
| Modules/Signatures | Modules/Signatures (string or class) |
| Prompt optimizers | Prompt tuners (templates/candidates), reflective |
| Hyperparameters | Parameter tuners (Bayesian/Grid/Random/LHS) |
| Pipelines | Sequential/Iterative/Branching pipelines |
| Metrics | MetricSpec + custom scorer, or ad‑hoc evaluate.metrics |

Hybrid without a monolith
- In LogiLLM, you compose prompt and param stages via pipelines to achieve hybrid optimization behavior.

Minimal example
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.optimizers.prompt.prompt_template_tuner import PromptTemplateTuner
from logillm.optimizers.parameters.parameter_tuner import BayesianParameterTuner
from logillm.optimizers.pipelines.core import SequentialOptimizationPipeline
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection
from logillm.optimizers.budget.types import Budget


def accuracy_scorer(*, y_pred, y_true, item):
    return 1.0 if (y_pred or {}).get("category") == (y_true or {}).get("category") else 0.0


async def main():
    register_provider(create_provider("openai", model="gpt-4.1-nano"), set_default=True)
    mod = Predict("text -> category: str")
    dataset = [
        {"inputs": {"text": "Please help with billing"}, "outputs": {"category": "billing"}},
        {"inputs": {"text": "My internet is down"}, "outputs": {"category": "technical"}},
    ]
    objective = Objective(
        metrics=[MetricSpec(name="accuracy", direction=MetricDirection.MAXIMIZE, scorer=accuracy_scorer, aggregator=lambda xs: sum(xs)/len(xs))]
    )
    pipeline = SequentialOptimizationPipeline([
        PromptTemplateTuner(catalog=["Classify the ticket.", "Return ONLY the category."]),
        BayesianParameterTuner(space={"temperature": (0.0, 1.2), "top_p": (0.5, 1.0)})
    ])
    res = pipeline.run(module=mod, dataset=dataset, objective=objective, budget=Budget(max_trials=10))
    print("Best fitness:", res.best_fitness)


if __name__ == "__main__":
    asyncio.run(main())
```

Next
- Explore Patterns for common multi‑module flows (retry/refine/react).
