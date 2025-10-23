"""
Reflective Optimizer (number reasoning)

What it shows
- Uses a reflective loop to propose and evaluate prompt/param improvements.
- Evaluates accuracy over a shared math word-problem dataset.
- Prints per-trial fitness/metrics and writes JSONL optimization logs.

Run
- uv run --with openai python examples/optimization/04_optimize_reflectively.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL (default gpt-4.1-nano)
- Writes logs to logs/optim_reflective.jsonl
"""
import asyncio
import json
import os
from typing import Any

from logillm.core.predict import Predict
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.optimizers.reflective.reflective_optimizer import ReflectiveOptimizer
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection
from logillm.optimizers.budget.types import Budget
from logillm.providers import create_provider, register_provider


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int,)):
        return int(value)
    s = str(value).strip()
    import re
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
        metrics=[MetricSpec(name="accuracy", direction=MetricDirection.MAXIMIZE, scorer=accuracy_scorer, aggregator=lambda xs: sum(xs)/len(xs))]
    )
    # Register JSONL optimization logger
    register_jsonl_logger(
        "logs/optim_reflective.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False
    )

    opt = ReflectiveOptimizer(provider=create_provider("openai", model=model), verbose=True)
    res = opt.run(module=mod, dataset=dataset, objective=objective, budget=Budget(), max_trials=6)

    # Print details per step (baseline + reflections)
    print("\n=== Reflective Optimization — Trial Details ===")
    def extract(muts: list[dict[str, Any]] | list) -> tuple[dict[str, Any], dict[str, Any]]:
        params: dict[str, Any] = {}
        prompt: dict[str, Any] = {}
        for m in muts:
            kind = getattr(m, "kind", None) or (m.get("kind") if isinstance(m, dict) else None)
            payload = getattr(m, "payload", None) or (m.get("payload") if isinstance(m, dict) else {})
            if kind == "parameter":
                params.update(payload or {})
            elif kind == "prompt":
                prompt.update(payload or {})
        return params, prompt

    best = None
    for i, tr in enumerate(res.trials, 1):
        params, prompt = extract(getattr(tr.trial, "mutations", []))
        print(f"- Trial {i} id={tr.trial.id} fitness={tr.fitness:.4f} metrics={tr.metrics}")
        if prompt:
            instr = prompt.get("instructions")
            print("  prompt.instructions:", (instr if len(str(instr)) < 160 else str(instr)[:160] + "…"))
        if params:
            print("  params:", params)
        if best is None or tr.fitness > best.fitness:
            best = tr

    print("\nBest fitness:", res.best_fitness)
    best_instr = getattr(getattr(res.optimized_module, "signature", None), "instructions", None)
    print("Best instruction:", (best_instr if not best_instr or len(str(best_instr)) < 160 else str(best_instr)[:160] + "…"))


if __name__ == "__main__":
    asyncio.run(main())
