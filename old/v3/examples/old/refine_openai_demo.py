"""
Refine + OpenAI Demo

Use the Refine module with an OpenAI-powered feedback function to iteratively
improve content. The LLM provides actionable feedback each iteration; the
Refine module applies heuristic refinements and tracks quality.

Usage:
  export OPENAI_API_KEY=your_key
  uv run python examples/refine_openai_demo.py \
    --profile technical \
    --content "the code dont work good and has bugs that makes it crash sometimes when u use it"
"""

from __future__ import annotations

import argparse
import asyncio
import os
from typing import Any

from logillm.providers.factory import ProviderFactory
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.modules.refine import Refine, RefinementProfile, RefinementIteration


class LLMFeedback(Signature):
    """Ask the LLM for targeted, actionable feedback for improvement."""

    instructions: str = (
        "You are a professional writing coach. Provide specific, actionable "
        "feedback to improve the content according to the given criteria. "
        "Focus on accuracy, clarity, completeness, coherence, and style. "
        "Do NOT rewrite the content; provide feedback only."
    )

    content: str = Input(description="Content to critique and improve")
    criteria: dict[str, Any] = Input(description="Target criteria for improvement", default_factory=dict)

    feedback: str = Output(description="Bullet-point feedback (<= 120 words)")


def build_provider_from_env():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: OPENAI_API_KEY environment variable is not set.")

    return ProviderFactory.create_openai(
        api_key=api_key,
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description="Refine content with OpenAI feedback")
    parser.add_argument(
        "--profile",
        choices=["technical", "academic", "creative"],
        default="technical",
        help="Refinement profile to use",
    )
    parser.add_argument(
        "--content",
        default=(
            "the code dont work good and has bugs that makes it crash sometimes "
            "when u use it"
        ),
        help="Initial content to refine",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Override max iterations (optional)",
    )

    args = parser.parse_args()

    # Build provider
    provider = build_provider_from_env()

    # Choose profile
    if args.profile == "academic":
        config = RefinementProfile.academic()
        criteria = {
            "required_elements": [
                "thesis or main claim",
                "supporting evidence",
                "logical flow",
            ],
            "topic_keywords": ["analysis", "argument", "evidence"],
        }
    elif args.profile == "creative":
        config = RefinementProfile.creative()
        criteria = {
            "required_elements": ["vivid imagery", "engaging tone"],
            "topic_keywords": ["narrative", "voice", "flow"],
        }
    else:  # technical
        config = RefinementProfile.technical()
        criteria = {
            "required_elements": [
                "clear problem statement",
                "cause of issue",
                "steps to resolve",
            ],
            "topic_keywords": ["code", "bug", "crash", "fix", "refactor"],
        }

    if args.max_iterations is not None:
        config.max_iterations = args.max_iterations

    refiner = Refine(config=config)

    # Accumulate usage per iteration
    usage_log: list[dict[str, int]] = []

    async def feedback_func(content: str) -> str:
        system_prompt = (
            "You are a precise editor. Provide feedback only, not rewritten text. "
            "Be concrete and practical. Max 120 words."
        )
        prediction = await provider.predict(
            LLMFeedback,
            content=content,
            criteria=criteria,
            system_prompt=system_prompt,
        )

        if getattr(prediction, "success", False) is not True:
            # Fall back to heuristic feedback if the model fails
            return "Improve clarity, fix grammar, add concrete details, and ensure a logical flow."

        # Track token usage if available
        usage = getattr(prediction, "usage", None)
        if usage:
            usage_log.append({
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            })

        return (prediction.outputs or {}).get("feedback", "")

    print("\nREFINE MODULE - OpenAI Feedback\n" + "=" * 44)
    print("Initial content:")
    print(args.content)

    iterations: list[RefinementIteration] = await refiner._refine_content_async(
        initial_content=args.content,
        target_criteria=criteria,
        feedback_func=feedback_func,
    )

    if not iterations:
        print("\nNo refinements performed.")
        return 0

    final = iterations[-1]
    first = iterations[0]

    print("\nFinal content:")
    print(final.output_content)

    print(f"\nIterations: {len(iterations)}")
    print(
        f"Quality improvement: +{(final.quality_score - first.quality_score):.0%}"
    )

    # Show brief per-iteration summary
    for it in iterations:
        snippet = (it.feedback or "").split("\n")[0][:120]
        print(
            f"\n  Iter {it.iteration_number}: score={it.quality_score:.2f}"
            f" | improvements: {', '.join(it.improvements[:2]) if it.improvements else 'n/a'}"
        )
        if snippet:
            print(f"    feedback: {snippet}...")

    # Aggregate usage
    if usage_log:
        total_prompt = sum(u.get("prompt_tokens", 0) for u in usage_log)
        total_completion = sum(u.get("completion_tokens", 0) for u in usage_log)
        total_tokens = sum(u.get("total_tokens", 0) for u in usage_log)
        print("\n--- OpenAI Usage (feedback calls) ---")
        print(f"Prompt tokens: {total_prompt}")
        print(f"Completion tokens: {total_completion}")
        print(f"Total tokens: {total_tokens}")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
