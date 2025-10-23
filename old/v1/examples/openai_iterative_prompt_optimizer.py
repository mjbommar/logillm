"""Iterative prompt optimization with OpenAI (provider-backed, evolving prompt).

This example demonstrates a tiny, realistic improvement loop:
- Start with a weak system instruction.
- Evaluate against a dataset where the correct answer is YES if the question
  mentions the digit '7', otherwise NO.
- Ask the OpenAI model to propose a better system instruction using the
  dataset and the model's own outputs as feedback.
- Accept the improved instruction if it increases ExactMatch.

Requirements
- Environment variable `OPENAI_API_KEY` must be set.
- Optional: `LOGILLM_TEST_OPENAI_MODEL` (defaults to "gpt-4.1-mini").

Run
    uv run python examples/openai_iterative_prompt_optimizer.py
"""

from __future__ import annotations

import json
import os
from typing import Any

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.core.types import Prediction
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.providers import create_provider


def evaluate_module(predict: Predict, dataset: list[dict[str, Any]], objective: Objective) -> tuple[float, list[Prediction]]:
    scores: list[float] = []
    preds: list[Prediction] = []
    em = ExactMatch()
    for item in dataset:
        pred = predict.call_sync(**item["inputs"])  # sync wrapper over async
        preds.append(pred)
        scores.append(em(y_pred=pred.outputs, y_true=item.get("outputs")))
    return mean(scores), preds


def propose_instruction(provider, dataset: list[dict[str, Any]], preds: list[Prediction], current_instruction: str) -> str:
    """Use the provider to propose a better system instruction.

    We ask the model to infer the rule from examples, then produce a strict system
    instruction that yields exactly YES or NO (uppercase), no extras.
    """
    # Build a compact summary of examples and current outputs
    examples = []
    for item, pred in zip(dataset, preds):
        examples.append(
            {
                "question": item["inputs"].get("question", ""),
                "expected": item.get("outputs", {}).get("answer", ""),
                "model_answer": (pred.outputs or {}).get("answer", ""),
            }
        )

    sys = (
        "You propose improved system instructions for a text model. "
        "Your output must be a single JSON object with an 'instruction' field only."
    )
    user = (
        "We need a system prompt that makes the model answer exactly 'YES' or 'NO' (uppercase), "
        "and nothing else. The correct rule is: answer YES if the question mentions the digit '7', "
        "otherwise NO. Based on the current instruction and examples, produce a better, precise instruction.\n\n"
        f"Current instruction:\n{current_instruction}\n\n"
        f"Examples (question, expected, model_answer):\n{json.dumps(examples, indent=2)}\n\n"
        "Constraints:\n- Always output exactly 'YES' or 'NO'.\n- No punctuation, no extra words.\n- Be explicit about the rule (digit '7').\n"
    )
    comp = provider.complete_sync(
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=200,
    )
    text = comp.text if hasattr(comp, "text") else str(comp)

    # Extract JSON object if wrapped in fences
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        try:
            obj = json.loads(text[start : end + 1])
            instr = obj.get("instruction")
            if isinstance(instr, str) and instr.strip():
                return instr.strip()
        except Exception:
            pass
    # Fallback: return the raw text as instruction
    return text.strip()


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY not set. Export it first, e.g.\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "Then re-run: uv run python examples/openai_iterative_prompt_optimizer.py"
        )

    model = os.environ.get("LOGILLM_TEST_OPENAI_MODEL", "gpt-4.1-mini")
    provider = create_provider("openai", model=model)

    # Predict module with initial weak instruction
    instruction = "You are helpful and concise."
    sig = parse_signature_string("question -> answer")
    sig.instructions = instruction
    predict_mod = Predict(sig, provider=provider)

    # Dataset defining the rule (mention of digit '7')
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

    print("\n=== Iterative Prompt Optimization (OpenAI) ===")
    print("Model:", model)
    for it in range(1, 4):  # up to 3 iterations
        score, preds = evaluate_module(predict_mod, dataset, objective)
        print(f"Iteration {it}: score={score:.3f}")
        if score >= 0.999:
            break
        new_instruction = propose_instruction(provider, dataset, preds, instruction)
        # Update module only if instruction changes
        if new_instruction and new_instruction != instruction:
            instruction = new_instruction
            # Update signature instructions in-place
            sig = parse_signature_string("question -> answer")
            sig.instructions = instruction
            predict_mod = Predict(sig, provider=provider)
            print("Updated instruction:\n", instruction)

    # Final evaluation
    final_score, _ = evaluate_module(predict_mod, dataset, objective)
    print("\nFinal score:", final_score)
    print("Final instruction:\n", instruction)


if __name__ == "__main__":
    main()
