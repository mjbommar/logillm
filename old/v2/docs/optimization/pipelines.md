# Pipelines

Compose multiple optimizer stages to approximate “hybrid” optimization. Use sequential, iterative, or branching pipelines.

At a glance

```mermaid
flowchart LR
  A[Stage 1: Prompt Tuning] --> B[Stage 2: Param Tuning]
  B --> C[(Best Module)]
```

| Pipeline | Use when | Notes |
|---|---|---|
| Sequential | Prompt → Params | Most common; clear wins |
| Iterative | Alternate stages until no improvement | Add patience to cap cycles |
| Branching | Competing pipelines | Picks best branch result |

Sequential pipeline (prompt → params) with informative prints + JSONL
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback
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
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)
    mod = Predict("text -> category: str")
    dataset = [
        {"inputs": {"text": "Please help with billing"}, "outputs": {"category": "billing"}},
        {"inputs": {"text": "My internet is down"}, "outputs": {"category": "technical"}},
    ]
    objective = Objective(
        metrics=[MetricSpec(name="accuracy", direction=MetricDirection.MAXIMIZE, scorer=accuracy_scorer, aggregator=lambda xs: sum(xs)/len(xs))]
    )

    register_jsonl_logger("logs/optim_pipeline.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False)

    pipeline = SequentialOptimizationPipeline([
        PromptTemplateTuner(catalog=[
            "Classify category as JSON with key 'category'.",
            "You are a classifier. Respond strictly as JSON with 'category'.",
        ], verbose=True),
        BayesianParameterTuner(space={"temperature": (0.0, 1.2), "top_p": (0.5, 1.0)}, n_warmup=4, n_candidates=40, verbose=True),
    ])
    res = pipeline.run(module=mod, dataset=dataset, objective=objective, budget=Budget(max_trials=10), max_trials=10)

    for tr in res.trials:
        params, instr = {}, None
        for m in getattr(tr.trial, "mutations", []):
            if getattr(m, "kind", "") == "parameter":
                params.update(getattr(m, "payload", {}) or {})
            if getattr(m, "kind", "") == "prompt":
                instr = (getattr(m, "payload", {}) or {}).get("instructions")
        print(tr.trial.id, tr.fitness, tr.metrics, "params=", params, "instr=", instr)
    print("Best fitness:", res.best_fitness)


if __name__ == "__main__":
    asyncio.run(main())
```

Iterative pipeline (repeat cycles)
- Wrap a list of stages in `IterativeOptimizationPipeline(stages=[...], max_cycles=3, patience=1)` to repeat until no improvement.

Branching pipeline (pick best branch)
- `BranchingOptimizationPipeline([pipeline_a, pipeline_b])` evaluates branches and selects the best result.

Tips
- When baseline outputs free‑form labels (e.g., “pricing”), add a prompt‑tuning stage that enumerates canonical labels (e.g., billing/technical/sales/support) before parameter tuning. This reliably converts synonyms to exact classes and makes the objective meaningful.

Links
- Previous: [Strategies](../optimization/strategies.md)
- Next: [Demonstrations](../optimization/demos.md)

Example
- `examples/optimization/03_pipeline_prompt_then_params.py`
