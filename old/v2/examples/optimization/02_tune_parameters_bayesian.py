"""
Bayesian Parameter Tuning (number reasoning)

What it shows
- Tunes only generation parameters (e.g., temperature, top_p) via Bayesian search.
- Evaluates accuracy over a shared math word-problem dataset.
- Prints per-trial fitness/metrics and writes JSONL optimization logs.

Run
- uv run --with openai python examples/optimization/02_tune_parameters_bayesian.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL (default gpt-4.1-nano)
- Writes logs to logs/optim_params.jsonl
"""
import asyncio
import json
import os
from typing import Any

from logillm.core.predict import Predict
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.optimizers.parameters.parameter_tuner import BayesianParameterTuner
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection
from logillm.optimizers.budget.types import Budget
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
        "logs/optim_params.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False
    )

    tuner = BayesianParameterTuner(
        space={"temperature": (0.0, 1.2), "top_p": (0.5, 1.0)}, n_warmup=4, n_candidates=40, verbose=True
    )
    res = tuner.run(
        module=mod, dataset=dataset, objective=objective, budget=Budget(), max_trials=8
    )

    # Detailed printout
    print("\n=== Parameter Tuning — Trial Details ===")
    def extract_params(muts: list[dict[str, Any]] | list) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for m in muts:
            kind = getattr(m, "kind", None) or (m.get("kind") if isinstance(m, dict) else None)
            payload = getattr(m, "payload", None) or (m.get("payload") if isinstance(m, dict) else {})
            if kind == "parameter":
                params.update(payload or {})
        return params

    best_trial = None
    for i, tr in enumerate(res.trials, 1):
        params = extract_params(getattr(tr.trial, "mutations", []))
        print(f"- Trial {i} id={tr.trial.id} fitness={tr.fitness:.4f} metrics={tr.metrics}")
        print("  params:", params)
        if best_trial is None or tr.fitness > best_trial.fitness:
            best_trial = tr

    print("\nBest fitness:", res.best_fitness)
    # Print best params (from best trial)
    if best_trial:
        best_params = extract_params(getattr(best_trial.trial, "mutations", []))
        print("Best params:", best_params)


if __name__ == "__main__":
    asyncio.run(main())
