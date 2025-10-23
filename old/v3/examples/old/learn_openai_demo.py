"""
Learn + OpenAI Demo

Uses few-shot examples with an OpenAI-backed signature to predict a category
for a new input. Prints prediction, confidence, and short reasoning.

Usage:
  export OPENAI_API_KEY=your_key
  uv run python examples/learn_openai_demo.py \
    --language Go --type compiled --typing static
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.providers.factory import ProviderFactory


class FewShotPredict(Signature):
    """Predict a category using provided examples and a new input."""

    # Note: Signature.instructions defaults are not preserved at runtime;
    # we pass an explicit system_prompt when calling predict.
    examples: List[Dict[str, Any]] = Input(description="Training examples: list of {input, output}")
    new_input: Dict[str, Any] = Input(description="New input to classify")

    prediction: str = Output(description="Predicted category")
    confidence: float = Output(description="Confidence in [0,1]")
    reasoning: str = Output(description="Brief explanation of the decision")
    similar_examples: List[int] = Output(description="Indices of most similar examples (optional)")


def build_provider() -> any:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: set OPENAI_API_KEY")
    return ProviderFactory.create_openai(
        api_key=api_key,
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )


def seed_language_examples() -> List[Dict[str, Any]]:
    return [
        {"input": {"language": "Python", "type": "interpreted", "typing": "dynamic"}, "output": "scripting"},
        {"input": {"language": "JavaScript", "type": "interpreted", "typing": "dynamic"}, "output": "web"},
        {"input": {"language": "TypeScript", "type": "transpiled", "typing": "static"}, "output": "web"},
        {"input": {"language": "C++", "type": "compiled", "typing": "static"}, "output": "systems"},
        {"input": {"language": "Rust", "type": "compiled", "typing": "static"}, "output": "systems"},
        {"input": {"language": "Ruby", "type": "interpreted", "typing": "dynamic"}, "output": "scripting"},
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Learn + OpenAI few-shot demo")
    ap.add_argument("--language", default="Go")
    ap.add_argument("--type", default="compiled")
    ap.add_argument("--typing", default="static")
    args = ap.parse_args()

    provider = build_provider()
    examples = seed_language_examples()
    new_input = {"language": args.language, "type": args.type, "typing": args.typing}

    system_prompt = (
        "You are a classifier. Learn from the given examples (pairs of input and output) "
        "and predict the best category for the new_input."
        "\nRules:\n"
        "- Explain briefly how examples informed your decision.\n"
        "- Return structured fields: prediction (string), confidence (0..1), reasoning (<= 60 words), "
        "similar_examples (array of indices into the examples list)."
    )

    pred = provider.predict(
        FewShotPredict,
        examples=examples,
        new_input=new_input,
        system_prompt=system_prompt,
    )

    if getattr(pred, "success", False) is not True:
        print("Prediction failed:", pred.error)
        return 2

    out = pred.outputs or {}
    print("Prediction:", out.get("prediction"))
    conf = out.get("confidence")
    print("Confidence:", f"{conf*100:.0f}%" if isinstance(conf, (int, float)) else conf)
    print("Reasoning:", out.get("reasoning"))

    sim = out.get("similar_examples") or []
    if isinstance(sim, list) and sim:
        print("Similar examples:")
        for i in sim[:3]:
            if isinstance(i, int) and 0 <= i < len(examples):
                ex = examples[i]
                print(f"  - {ex['input']['language']} -> {ex['output']}")

    usage = getattr(pred, "usage", None)
    if usage:
        print("\n--- Usage ---")
        print(f"Prompt tokens: {getattr(usage, 'prompt_tokens', 0)}")
        print(f"Completion tokens: {getattr(usage, 'completion_tokens', 0)}")
        print(f"Total tokens: {getattr(usage, 'total_tokens', 0)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

