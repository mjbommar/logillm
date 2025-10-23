"""Bootstrapped few-shot example generation with OpenAI.

This example shows how to iteratively bootstrap few-shot demonstrations for a
simple binary classification task: answer YES if a question contains the digit
'7', otherwise NO. We start with minimal instructions (format-only), then:

1) Run the model on a small labeled dataset.
2) Add mistakes (with correct labels) as few-shot demos.
3) Repeat for a few rounds until accuracy plateaus or demo budget is full.

Notes
- Uses the core `Predict` module’s built-in few-shot support via `add_demos`.
- Demonstrations are added as dicts with `inputs` and `outputs` keys.
- We prefer adding incorrect items to teach the model the rule; if none are
  available, we fill remaining demo slots with correct-but-unseen items for
  coverage.

Requirements
- Set `OPENAI_API_KEY` in the environment.
- Optional: `LOGILLM_TEST_OPENAI_MODEL` (defaults to "gpt-4.1-mini").

Run
    uv run python examples/openai_bootstrapped_fewshot.py
"""

from __future__ import annotations

import os
from typing import Any

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.core.types import Prediction
from logillm.optimizers.metrics import ExactMatch
from logillm.optimizers.metrics.aggregators import mean
from logillm.providers import create_provider


def evaluate_module(predict: Predict, dataset: list[dict[str, Any]]) -> tuple[float, list[Prediction]]:
    """Evaluate with ExactMatch on a labeled dataset."""
    em = ExactMatch()
    scores: list[float] = []
    preds: list[Prediction] = []
    for item in dataset:
        pred = predict.call_sync(**item["inputs"])  # sync wrapper
        preds.append(pred)
        scores.append(em(y_pred=pred.outputs, y_true=item.get("outputs")))
    return mean(scores), preds


def select_bootstrap_demos(
    dataset: list[dict[str, Any]],
    preds: list[Prediction],
    used_indices: set[int],
    *,
    max_add: int,
) -> list[dict[str, Any]]:
    """Pick up to `max_add` demos to add, prioritizing mistakes.

    - First choose items the model got wrong (to teach corrections).
    - If fewer than `max_add` are available, fill with correct-but-unseen items.
    - Avoid duplicates using `used_indices`.
    """
    to_add: list[int] = []

    # Identify incorrect and correct indices
    incorrect: list[int] = []
    correct: list[int] = []
    for i, (item, pred) in enumerate(zip(dataset, preds)):
        if i in used_indices:
            continue
        y_true = item.get("outputs", {})
        y_pred = pred.outputs or {}
        if y_true == y_pred:
            correct.append(i)
        else:
            incorrect.append(i)

    # Prioritize mistakes
    for i in incorrect:
        if len(to_add) >= max_add:
            break
        to_add.append(i)
    # Fill with correct-but-unseen for coverage
    for i in correct:
        if len(to_add) >= max_add:
            break
        to_add.append(i)

    demos: list[dict[str, Any]] = []
    for i in to_add:
        used_indices.add(i)
        item = dataset[i]
        demos.append(
            {
                "inputs": item.get("inputs", {}),
                # Always use ground-truth outputs when available
                "outputs": item.get("outputs", {}),
                "source": "bootstrap",
                "score": 1.0,  # For bookkeeping only
            }
        )
    return demos


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY not set. Export it first, e.g.\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "Then re-run: uv run python examples/openai_bootstrapped_fewshot.py"
        )

    model = os.environ.get("LOGILLM_TEST_OPENAI_MODEL", "gpt-4.1-mini")
    provider = create_provider("openai", model=model)

    # Minimal instruction: format-only. The rule must be learned from examples.
    instruction = (
        "Respond with exactly one word: YES or NO (uppercase only). "
        "Use the examples to infer the rule. Do not add extra text."
    )
    sig = parse_signature_string("question -> answer")
    sig.instructions = instruction

    # Keep a small demo budget to illustrate impact
    max_demos = 4
    predict_mod = Predict(sig, provider=provider, max_demos=max_demos)

    # Labeled datasets encoding the rule: answer YES iff the question contains the digit '7'
    # Train set (used for bootstrapping demos)
    train_dataset = [
        {"inputs": {"question": "Does this contain digit 7? 1234567"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Is there a 7 here? abcdef"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "Check: 888888"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "The number is 17"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Numbers: 2468"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "Write the word seven"}, "outputs": {"answer": "NO"}},
    ]

    # Holdout set (never used for demo selection; reports generalization)
    holdout_dataset = [
        {"inputs": {"question": "Lucky number seven?"}, "outputs": {"answer": "NO"}},  # word, not digit
        {"inputs": {"question": "Order #7-XYZ"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "se7en"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "I have seven apples"}, "outputs": {"answer": "NO"}},
    ]

    print("\n=== Bootstrapped Few-Shot (OpenAI) ===")
    print("Model:", model)

    used_indices: set[int] = set()  # indices within train_dataset that are already added as demos
    best = 0.0  # track best train score
    patience = 1
    no_improve = 0
    rounds = 3

    for r in range(1, rounds + 1):
        train_score, train_preds = evaluate_module(predict_mod, train_dataset)
        holdout_score, _ = evaluate_module(predict_mod, holdout_dataset)
        print(
            f"Round {r}: train={train_score:.3f}, holdout={holdout_score:.3f}, "
            f"demos_used={len(predict_mod.demo_manager.get_best())}"
        )

        if train_score > best + 1e-9:
            best = train_score
            no_improve = 0
        else:
            no_improve += 1

        # Stop if perfect (train), patience exceeded, or demo budget already full
        if (
            train_score >= 0.999
            or no_improve > patience
            or len(predict_mod.demo_manager.get_best()) >= max_demos
        ):
            break

        # Add up to N new bootstrap demos this round
        add_n = min(2, max_demos - len(predict_mod.demo_manager.get_best()))
        new_demos = select_bootstrap_demos(train_dataset, train_preds, used_indices, max_add=add_n)
        if not new_demos:
            print("No new demos to add; stopping.")
            break
        predict_mod.add_demos(new_demos)
        print("Added demos:")
        for d in new_demos:
            q = d["inputs"].get("question", "?")
            a = d["outputs"].get("answer", "?")
            print(f"  - {q}  ->  {a}")

    # Final evaluation
    final_train, _ = evaluate_module(predict_mod, train_dataset)
    final_holdout, _ = evaluate_module(predict_mod, holdout_dataset)
    print("\nFinal train:", final_train)
    print("Final holdout:", final_holdout)
    print("Demos used:", len(predict_mod.demo_manager.get_best()))
    if predict_mod.demo_manager.get_best():
        print("First demo:")
        d = predict_mod.demo_manager.get_best()[0]
        print("  input:", d.inputs)
        print("  output:", d.outputs)


if __name__ == "__main__":
    main()
