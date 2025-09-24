# Optimization — Overview

Optimization improves performance on labeled data by searching over prompts, hyperparameters, or both (via pipelines). You define:
- A module to optimize (e.g., a `Predict` classifier)
- A small labeled dataset
- An objective (metrics + aggregation)
- One or more optimizer stages

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Process at a glance

```mermaid
flowchart LR
    D[Dataset] --> E[Evaluator]
    M[Module] --> E
    E --> J[Objective]
    subgraph Search
      O[Optimizer] -- propose --> T[Trial]
      T --> M
      J -- fitness --> O
    end
    O --> B[(Best Module)]
```

## Dataset shape
```python
# Each item contains inputs (for the module) and expected outputs for scoring
sample = {
    "inputs": {"text": "Please help with billing"},
    "outputs": {"category": "billing"}
}
```

## Objective and scoring
- Use `MetricSpec` with a custom `scorer(y_pred, y_true, item)` that returns a float in [0, 1].
- Aggregate per-item scores (e.g., mean) to a single objective value.

## Minimal evaluation
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection
from logillm.optimizers.evaluate.dataset_evaluator import DatasetEvaluator


def accuracy_scorer(*, y_pred, y_true, item):
    return 1.0 if (y_pred or {}).get("category") == (y_true or {}).get("category") else 0.0


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    clf = Predict("text -> category: str")

    dataset = [
        {"inputs": {"text": "Please help with billing"}, "outputs": {"category": "billing"}},
        {"inputs": {"text": "My internet is down"}, "outputs": {"category": "technical"}},
    ]

    objective = Objective(
        metrics=[MetricSpec(name="accuracy", direction=MetricDirection.MAXIMIZE, scorer=accuracy_scorer, aggregator=lambda xs: sum(xs)/len(xs))]
    )

    evaluator = DatasetEvaluator(objective)
    result = evaluator.evaluate(module=clf, dataset=dataset)
    print("Fitness:", result.fitness, " Metrics:", result.metrics)


if __name__ == "__main__":
    asyncio.run(main())
```

## Observability

💡 **Tip:** For full audit trails, register `OptimizationJSONLCallback` to write JSONL lines for every optimization event (start, evaluations, end).

💡 **Tip:** Example registration: `register_jsonl_logger("logs/optim.jsonl", callback_type=OptimizationJSONLCallback)`

## Examples

- `examples/optimization/01_overview_evaluation.py`

## Next Steps

- Read [Metrics](./metrics.md) for guidance on writing robust scorers
- Explore [Strategies](./strategies.md) (prompt vs parameter vs reflective) and [Pipelines](./pipelines.md) to compose them
- Learn how to prepare data in [Datasets](./datasets.md)

## Links

- Previous: [Logging & Debugging](../core-concepts/logging-debugging.md)
- Next: [Metrics](./metrics.md)
