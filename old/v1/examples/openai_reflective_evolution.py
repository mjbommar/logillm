"""Reflective evolution optimizer (provider-backed when available).

This example uses the new ReflectiveOptimizer to improve a system instruction
for the 'digit 7' YES/NO task. It evaluates a baseline, reflects using
predictions vs. ground truth, proposes a better instruction, and iterates
with patience.

Requirements
- Set `OPENAI_API_KEY`. Optional `LOGILLM_TEST_OPENAI_MODEL` (defaults to gpt-4.1-mini).

Run
    uv run python examples/openai_reflective_evolution.py
"""

from __future__ import annotations

import os

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.optimizers.budget.types import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.reflective import ReflectiveOptimizer
from logillm.providers import create_provider


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY not set. Export it first, e.g.\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "Then re-run: uv run python examples/openai_reflective_evolution.py"
        )

    model = os.environ.get("LOGILLM_TEST_OPENAI_MODEL", "gpt-4.1-mini")
    provider = create_provider("openai", model=model)

    # Weak initial instruction
    sig = parse_signature_string("question -> answer")
    sig.instructions = "You are helpful and concise."
    mod = Predict(sig, provider=provider)

    dataset = [
        {"inputs": {"question": "Does this contain digit 7? 1234567"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Is there a 7 here? abcdef"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "Check: 888888"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "The number is 17"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Numbers: 2468"}, "outputs": {"answer": "NO"}},
    ]

    objective = Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )

    budget = Budget(max_trials=4, patience=1)

    print("\n=== Reflective Evolution (OpenAI) ===")
    print("Model:", model)
    opt = ReflectiveOptimizer(provider=provider, verbose=True)
    res = opt.run(module=mod, dataset=dataset, objective=objective, budget=budget)

    print("\nBest fitness:", res.best_fitness)
    best_sig = getattr(res.optimized_module, "signature", None)
    instr = getattr(best_sig, "instructions", None)
    if instr:
        print("Best instruction:\n", instr)


if __name__ == "__main__":
    main()

