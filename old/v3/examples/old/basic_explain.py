"""
Basic Explain example using the OpenAI provider.

This script shows how to:
- Define a Signature that requests structured explanation steps
- Create a real provider (OpenAI) via ProviderFactory
- Call the provider to get a REAL LLM output
- Optionally convert to core ExplanationStep and pretty-print

Usage:
  export OPENAI_API_KEY=your_key
  python examples/basic_explain.py --task "Design a REST API for a to-do app" --detail detailed
"""

from __future__ import annotations

import os
import sys
import argparse
from typing import Optional

from pydantic import BaseModel

from logillm.providers.factory import ProviderFactory
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.modules.explain import ExplanationStep, Explain, ExplainConfig


class StepModel(BaseModel):
    """Structured step returned by the LLM (matches ExplanationStep fields)."""

    step_number: int
    description: str
    reasoning: Optional[str] = None
    outcome: Optional[str] = None
    confidence: Optional[float] = None
    prerequisites: list[str] | None = None


class ExplainSteps(Signature):
    """Signature for getting step-by-step explanations from an LLM."""

    instructions: str = (
        "You are an expert reasoning assistant. Break the task into clear, "
        "numbered steps. Fill all fields. Confidence is 0..1."
    )

    task: str = Input(description="Task to explain step by step")
    detail_level: str = Input("medium", description="basic|medium|detailed")

    steps: list[StepModel] = Output(description="Step-by-step plan")


def build_provider_from_env():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    # Create an OpenAI provider with a sensible default model
    return ProviderFactory.create_openai(
        api_key=api_key,
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Basic Explain using OpenAI provider")
    parser.add_argument(
        "--task",
        required=True,
        help="Task to explain step-by-step"
    )
    parser.add_argument(
        "--detail",
        default="medium",
        choices=["basic", "medium", "detailed"],
        help="Level of detail for the explanation"
    )
    parser.add_argument(
        "--format",
        default="markdown",
        choices=["text", "markdown", "html"],
        help="Output format for printing the explanation"
    )

    args = parser.parse_args()

    provider = build_provider_from_env()

    # Call the provider synchronously to get real LLM output
    prediction = provider.predict(ExplainSteps, task=args.task, detail_level=args.detail)

    if getattr(prediction, "success", False) is not True:
        print(f"LLM prediction failed: {prediction.error}", file=sys.stderr)
        return 2

    # Convert provider outputs to ExplanationStep for pretty formatting
    # Be defensive: some providers may return nulls for optional fields.
    raw_steps = prediction.outputs.get("steps", [])
    steps: list[ExplanationStep] = []
    for idx, s in enumerate(raw_steps, start=1):
        # Normalize to dict
        if isinstance(s, BaseModel):
            sd = s.model_dump()
        else:
            try:
                sd = dict(s)
            except Exception:
                # Fallback if not a mapping
                continue

        # Coerce/Default fields to satisfy ExplanationStep types
        step_number = sd.get("step_number") or idx
        description = sd.get("description") or ""
        reasoning = sd.get("reasoning") or ""
        outcome = sd.get("outcome")

        conf = sd.get("confidence")
        try:
            confidence = float(conf) if conf is not None else 1.0
        except (TypeError, ValueError):
            confidence = 1.0

        prereqs = sd.get("prerequisites") or []
        if not isinstance(prereqs, list):
            prereqs = [str(prereqs)]
        prereqs = [str(p) for p in prereqs]

        steps.append(
            ExplanationStep(
                step_number=int(step_number),
                description=description,
                reasoning=reasoning,
                outcome=outcome,
                confidence=confidence,
                prerequisites=prereqs,
            )
        )

    # Pretty print using Explain's formatter utilities
    ex = Explain(ExplainConfig(detail_level=args.detail))
    formatted = ex.format_explanation(steps, format_type=args.format)
    print(formatted)

    # Optional: print usage/cost metadata if available
    usage = getattr(prediction, "usage", None)
    if usage:
        print("\n--- Usage ---")
        print(f"Prompt tokens: {getattr(usage, 'prompt_tokens', 0)}")
        print(f"Completion tokens: {getattr(usage, 'completion_tokens', 0)}")
        print(f"Total tokens: {getattr(usage, 'total_tokens', 0)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
