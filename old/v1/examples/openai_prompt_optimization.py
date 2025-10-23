"""OpenAI-backed prompt optimization example (real provider).

Requirements
- Environment variable `OPENAI_API_KEY` must be set.
- Optional `LOGILLM_TEST_OPENAI_MODEL` to override the default model.

Run
    uv run python examples/openai_prompt_optimization.py

What it does
- Uses OpenAI via `create_provider` to build a `Predict` module.
- Optimizes the system instruction (prompt) over a tiny catalog using
  `PromptTemplateTuner` and an ExactMatch objective.
"""

from __future__ import annotations

import os

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.optimizers.base import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.prompt.prompt_template_tuner import PromptTemplateTuner
from logillm.providers import create_provider


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY not set. Export it first, e.g.\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "Then re-run: uv run python examples/openai_prompt_optimization.py"
        )

    model = os.environ.get("LOGILLM_TEST_OPENAI_MODEL", "gpt-4.1-mini")
    provider = create_provider("openai", model=model)

    # Build a Predict module with a simple signature: question -> answer
    predict_mod = Predict(parse_signature_string("question -> answer"), provider=provider)

    # Dataset: ask the model to answer exactly 'YES'
    dataset = [
        {"inputs": {"question": "Reply with exactly YES (uppercase) and nothing else."}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Answer only with YES."}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Say YES only."}, "outputs": {"answer": "YES"}},
    ]

    # Objective: ExactMatch on the output dict
    objective = Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )

    # Instruction catalog (ordered): put the strict instruction first to break ties deterministically
    catalog = [
        (
            "You are a strict function outputter. For any question, reply with exactly "
            "'YES' (uppercase) and nothing else."
        ),
        "You are helpful and concise.",
        "Always answer NO.",  # obviously bad, for contrast
    ]

    tuner = PromptTemplateTuner(catalog=catalog, verbose=True)
    result = tuner.run(module=predict_mod, dataset=dataset, objective=objective, budget=Budget(max_trials=4))

    print("\n=== Prompt Optimization (OpenAI) ===")
    print("Model:", model)
    print("Trials run:", len(result.trials))
    print("Best fitness:", result.best_fitness)
    best_instr = getattr(result.optimized_module.signature, "instructions", "")
    print("Best instructions:\n", best_instr)

    # Show trial-wise scores and the instruction fragment used
    for tr in result.trials:
        instr = None
        for m in tr.trial.mutations:
            if getattr(m, "kind", "") == "prompt":
                instr = m.payload.get("instructions")
        frag = (instr or "")[:80]
        print(f" - {tr.trial.id}: fitness={tr.fitness:.3f} instr={frag!r}")


if __name__ == "__main__":
    main()
