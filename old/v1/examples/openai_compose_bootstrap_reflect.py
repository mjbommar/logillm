"""Compose demo bootstrapping + reflective instruction tuning (OpenAI-backed).

This example runs two stages sequentially:
1) Bootstrapped demo selection: self-solve training set, pick K labeled demos.
2) Reflective instruction tuning: evaluate baseline, reflect using predictions, propose a better instruction.

Requirements
- Set `OPENAI_API_KEY`. Optional: `LOGILLM_TEST_OPENAI_MODEL` (defaults to gpt-4.1-mini).

Run
    uv run python examples/openai_compose_bootstrap_reflect.py
"""

from __future__ import annotations

import os

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.optimizers.budget.types import Budget
from logillm.optimizers.demos import BootstrappedDemoSelector
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.pipelines import SequentialOptimizerRunner
from logillm.optimizers.reflective import ReflectiveOptimizer
from logillm.providers import create_provider


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY not set. Export it first, e.g.\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "Then re-run: uv run python examples/openai_compose_bootstrap_reflect.py"
        )

    model = os.environ.get("LOGILLM_TEST_OPENAI_MODEL", "gpt-4.1-mini")
    provider = create_provider("openai", model=model)

    sig = parse_signature_string("question -> answer")
    sig.instructions = "Answer YES or NO based on the question."
    mod = Predict(sig, provider=provider, max_demos=4)

    train_dataset = [
        {"inputs": {"question": "Does this contain digit 7? 1234567"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Is there a 7 here? abcdef"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "Check: 888888"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "The number is 17"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Numbers: 2468"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "Lucky number seven?"}, "outputs": {"answer": "NO"}},
    ]

    objective = Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )

    stages = [
        (BootstrappedDemoSelector(k=3, verbose=True), Budget(max_trials=1)),  # one pass to build demos
        (ReflectiveOptimizer(provider=provider, verbose=True), Budget(max_trials=3, patience=1)),
    ]
    runner = SequentialOptimizerRunner(stages)

    print("\n=== Compose: Bootstrap + Reflect (OpenAI) ===")
    print("Model:", model)
    res = runner.run(module=mod, dataset=train_dataset, objective=objective)

    print("\nBest fitness:", res.best_fitness)
    best_sig = getattr(res.optimized_module, "signature", None)
    instr = getattr(best_sig, "instructions", None)
    if instr:
        print("Best instruction:\n", instr)
    print("\nStages summary:")
    for s in res.metadata.get("stages", []):
        print(f" - {s['name']}: best_fitness={s['best_fitness']:.3f}")


if __name__ == "__main__":
    main()

