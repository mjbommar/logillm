# Demonstrations

Demonstrations (few‑shot examples) guide the model by showing input→output pairs. You can add, clear, and manage them directly.

Basics
```python
from logillm.core.predict import Predict

mod = Predict("text -> category: str")
mod.add_demo({"inputs": {"text": "Charge dispute"}, "outputs": {"category": "billing"}})
mod.add_demo({"inputs": {"text": "Cannot connect"}, "outputs": {"category": "technical"}})

# Clear when needed
mod.clear_demos()
```

Bootstrapped selection (advanced)
- For larger datasets, selectors like `BootstrappedDemoSelector` can sample and choose effective demos automatically.
- See `logillm.optimizers.demos.bootstrapped_demo_selector` for details.

Bootstrapped selection example (prints selected demos)
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback
from logillm.optimizers.demos.bootstrapped_demo_selector import BootstrappedDemoSelector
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
        {"inputs": {"text": "I have a question about pricing"}, "outputs": {"category": "sales"}},
        {"inputs": {"text": "How do I reset my password?"}, "outputs": {"category": "support"}},
    ]
    objective = Objective(
        metrics=[MetricSpec(name="accuracy", direction=MetricDirection.MAXIMIZE, scorer=accuracy_scorer, aggregator=lambda xs: sum(xs)/len(xs))]
    )

    register_jsonl_logger("logs/optim_demos.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False)

    selector = BootstrappedDemoSelector(k=2, verbose=True)
    res = selector.run(module=mod, dataset=dataset, objective=objective, budget=Budget(max_trials=1))
    for tr in res.trials:
        demos = []
        for m in getattr(tr.trial, "mutations", []):
            if getattr(m, "kind", "") == "demo":
                payload = getattr(m, "payload", {}) or {}
                demos = payload.get("selected", payload) if isinstance(payload, dict) else payload
        print(tr.trial.id, tr.fitness, tr.metrics)
        for d in demos:
            print(" -", (d.get("inputs", {}) or {}).get("text"), "->", (d.get("outputs", {}) or {}).get("category"))


if __name__ == "__main__":
    asyncio.run(main())
```

Tips
- Keep demos concise and representative.
- Prefer consistent formatting and field coverage.

Links
- Previous: [Pipelines](../optimization/pipelines.md)
- Next: [Multimodal](../multimodal/multimodal.md)

Example
- `examples/optimization/05_select_demos_bootstrapped.py`
