# Strategies

LogiLLM offers modular optimizers. You can tune prompts, hyperparameters, or use reflective strategies. Compose them via pipelines for hybrid behavior.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## At a glance

| Strategy | Best for | Tradeoffs | Example |
|---|---|---|---|
| Prompt template catalog | Fast wins by trying curated instructions | Needs a good catalog | `examples/optimization/01_tune_prompt_templates.py` |
| Bayesian parameter tuning | Fine‑tuning generation behavior | More trials; converges gradually | `examples/optimization/02_tune_parameters_bayesian.py` |
| Sequential pipeline | Combine prompt → params | More setup; best results | `examples/optimization/03_pipeline_prompt_then_params.py` |
| Reflective optimizer | LLM proposes next improvements | Can wander; insightful | `examples/optimization/04_optimize_reflectively.py` |
| Demo bootstrapping | Few‑shot selection from data | Needs representative data | `examples/optimization/05_select_demos_bootstrapped.py` |

## Prompt template tuning (with informative prints + JSONL)
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback
from logillm.optimizers.prompt.prompt_template_tuner import PromptTemplateTuner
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

    register_jsonl_logger("logs/optim_prompt.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False)

    tuner = PromptTemplateTuner(catalog=[
        "Classify the support ticket category. Return JSON {\"category\":...}",
        "You are a classifier. Respond strictly as JSON with key 'category'.",
    ], verbose=True)

    res = tuner.run(module=mod, dataset=dataset, objective=objective, budget=Budget(max_trials=5))
    print("Best fitness:", res.best_fitness)
    for tr in res.trials:
        muts = getattr(tr.trial, "mutations", [])
        prompt = next((m.payload for m in muts if getattr(m, "kind", "") == "prompt"), {})
        print(tr.trial.id, tr.fitness, tr.metrics, "prompt=", prompt.get("instructions"))


if __name__ == "__main__":
    asyncio.run(main())
```

## Hyperparameter tuning (Bayesian, with informative prints + JSONL)
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback
from logillm.optimizers.parameters.parameter_tuner import BayesianParameterTuner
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

    register_jsonl_logger("logs/optim_params.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False)

    tuner = BayesianParameterTuner(space={"temperature": (0.0, 1.2), "top_p": (0.5, 1.0)}, n_warmup=4, n_candidates=40, verbose=True)
    res = tuner.run(module=mod, dataset=dataset, objective=objective, budget=Budget(max_trials=8))
    for tr in res.trials:
        params = {}
        for m in getattr(tr.trial, "mutations", []):
            if getattr(m, "kind", "") == "parameter":
                params.update(getattr(m, "payload", {}) or {})
        print(tr.trial.id, tr.fitness, tr.metrics, "params=", params)
    print("Best fitness:", res.best_fitness)


if __name__ == "__main__":
    asyncio.run(main())
```

## Reflective instruction optimization (with informative prints + JSONL)
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback
from logillm.optimizers.reflective.reflective_optimizer import ReflectiveOptimizer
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

    register_jsonl_logger("logs/optim_reflective.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False)

    opt = ReflectiveOptimizer(provider=create_provider("openai", model="gpt-4.1-nano"), verbose=True)
    res = opt.run(module=mod, dataset=dataset, objective=objective, budget=Budget(max_trials=6))
    for tr in res.trials:
        instr = None
        for m in getattr(tr.trial, "mutations", []):
            if getattr(m, "kind", "") == "prompt":
                instr = (getattr(m, "payload", {}) or {}).get("instructions")
        print(tr.trial.id, tr.fitness, tr.metrics, "instruction=", instr)
    print("Best fitness:", res.best_fitness)


if __name__ == "__main__":
    asyncio.run(main())
```

## Examples

- `examples/optimization/01_tune_prompt_templates.py`
- `examples/optimization/02_tune_parameters_bayesian.py`
- `examples/optimization/04_optimize_reflectively.py`

## Tips

💡 **Tip:** If a stage quickly reaches perfect accuracy, reduce noise by adding patience=1 to its Budget (stop after the first non‑improving trial) or switch the objective to include efficiency (e.g., minimize temperature/cost under accuracy ≥ threshold).

## Next Steps

- Read [Pipelines](./pipelines.md) to learn how to compose multiple optimization stages

## Links

- Previous: [Metrics](./metrics.md)
- Next: [Pipelines](./pipelines.md)
