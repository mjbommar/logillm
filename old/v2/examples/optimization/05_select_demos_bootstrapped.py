"""
Bootstrapped Demo Selection (number reasoning)

What it shows
- Selects few-shot demos automatically from the dataset to improve performance.
- Evaluates accuracy over a shared math word-problem dataset.
- Prints selected demos and writes JSONL optimization logs.

Run
- uv run --with openai python examples/optimization/05_select_demos_bootstrapped.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL (default gpt-4.1-nano)
- Writes logs to logs/optim_demos.jsonl
"""
import asyncio
import os
from typing import Any

from logillm.core.predict import Predict
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.optimizers.demos.bootstrapped_demo_selector import BootstrappedDemoSelector
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection
from logillm.optimizers.budget.types import Budget
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback


def read_jsonl(path: str) -> list[dict]:
    import json
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _to_int(value):
    if value is None:
        return None
    if isinstance(value, int):
        return value
    import re
    s = str(value).strip()
    m = re.search(r"-?\d+", s)
    return int(m.group(0)) if m else None


def accuracy_scorer(*, y_pred, y_true, item):
    pred = _to_int((y_pred or {}).get("result"))
    true = _to_int((y_true or {}).get("result"))
    if pred is None or true is None:
        return 0.0
    return 1.0 if pred == true else 0.0


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    mod = Predict("text -> result: int", adapter=JSONAdapter())
    dataset = read_jsonl("examples/datasets/math_words.jsonl")
    objective = Objective(
        metrics=[
            MetricSpec(
                name="accuracy",
                direction=MetricDirection.MAXIMIZE,
                scorer=accuracy_scorer,
                aggregator=lambda xs: sum(xs) / len(xs),
            )
        ]
    )

    register_jsonl_logger(
        "logs/optim_demos.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False
    )

    selector = BootstrappedDemoSelector(k=2, verbose=True)
    res = selector.run(module=mod, dataset=dataset, objective=objective, budget=Budget(max_trials=1))

    print("\n=== Bootstrapped Demo Selection ===")
    for tr in res.trials:
        demos = []
        for m in getattr(tr.trial, "mutations", []):
            if getattr(m, "kind", "") == "demo":
                payload = getattr(m, "payload", {}) or {}
                demos = payload.get("selected", payload) if isinstance(payload, dict) else payload
        print(f"Trial {tr.trial.id} fitness={tr.fitness:.4f} metrics={tr.metrics}")
        print("Selected demos:")
        for d in demos:
            inp = (d.get("inputs", {}) or {}).get("text")
            out = (d.get("outputs", {}) or {}).get("result")
            print(" -", inp, "->", out)


if __name__ == "__main__":
    asyncio.run(main())
