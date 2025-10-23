"""
Hello World: Instruction Optimization (Works with real providers)

What this does
- Defines a tiny classification signature (support tickets → category)
- Uses OpenAI gpt-4.1-mini (four dot one mini) as the provider
- Starts from a weak prompt ("classify this")
- Improves the prompt over 2–3 steps using LogiLLM's propose + evaluate loop
- Prints the prompt at each step and the dataset score

Run it
  uv run python examples/hello_world_instruction_optimization.py \
    --model gpt-4.1-mini --steps 3 --metric accuracy

Requirements
- OPENAI_API_KEY must be set (a .env in CWD is auto-loaded)
- This example uses real API calls; costs are tiny given the small dataset

Notes
- The first optimization step makes the big improvement by enumerating categories
  and constraining output to JSON. Further steps may converge (no change), which
  is expected for this simple task.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from typing import Any

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.evaluate.dataset import evaluate_dataset
from logillm.optimizers.observability import OptimizationJSONLWriter
from logillm.optimizers.propose.instructions import propose_instruction_clarify
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    """Simple classification signature: categorize a support ticket."""

    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


DATASET: list[dict[str, Any]] = [
    {"text": "I was charged twice for last month.", "category": "billing"},
    {"text": "My invoice has the wrong amount.", "category": "billing"},
    {"text": "I need a refund for an accidental purchase.", "category": "billing"},
    {"text": "The app crashes whenever I try to upload a file.", "category": "technical"},
    {"text": "I keep getting an error when I click save.", "category": "technical"},
    {"text": "The site is extremely slow on my computer.", "category": "technical"},
    {"text": "I can't log in to my account.", "category": "account"},
    {"text": "Please help me reset my password.", "category": "account"},
    {"text": "I want to change the email on my account.", "category": "account"},
]

CATEGORIES = ["billing", "technical", "account"]


async def main() -> None:
    parser = argparse.ArgumentParser(description="Hello World: Instruction Optimization")
    parser.add_argument("--model", default="gpt-4.1-mini", help="OpenAI model (default: gpt-4.1-mini)")
    parser.add_argument(
        "--start-prompt",
        default="classify this",
        help="Initial instructions/prompt (default: 'classify this')",
    )
    parser.add_argument("--steps", type=int, default=3, help="Number of steps (2–3 recommended)")
    parser.add_argument("--metric", default="accuracy", help="Metric to optimize (accuracy or judge)")
    parser.add_argument(
        "--adapter",
        default="json",
        choices=["json", "chat", "xml", "yaml"],
        help="Adapter format (default: json)",
    )
    args = parser.parse_args()

    # Build provider (OpenAI) – API key comes from env/.env
    api_key = os.getenv("OPENAI_API_KEY", "")
    provider = ProviderFactory.create_openai(api_key=api_key, model=args.model)

    # Normalize adapter
    adapter = AdapterFormat(args.adapter)

    # Step 0: baseline with the starting prompt
    current_prompt = args.start_prompt
    print("\n=== Hello World: Instruction Optimization ===")
    print(f"Provider: OpenAI / model={args.model}")
    print(f"Adapter: {adapter.value}")
    print(f"Metric: {args.metric}")
    print(f"Categories: {', '.join(CATEGORIES)}")

    def _show_result(step: int, prompt: str, score: float, details: dict[str, Any]) -> None:
        print(f"\n--- Step {step} ---")
        print("Prompt:")
        print(prompt)
        m = details.get("metrics", {})
        usage = details.get("usage", {})
        print(f"Score: {score:.3f}  Metrics: {m}")
        if usage:
            print(
                "Usage: tokens(prompt/compl/total)="
                f"{usage.get('prompt_tokens', 0)}/"
                f"{usage.get('completion_tokens', 0)}/"
                f"{usage.get('total_tokens', 0)}  cost=${usage.get('total_cost', 0.0):.4f}"
            )

    # JSONL writer for observability (masked)
    writer = OptimizationJSONLWriter("logs/hello_world.jsonl")

    # Evaluate baseline
    s0, d0 = await evaluate_dataset(
        writer=writer,
        run_id="hello_world_run",
        trial_id="baseline",
        provider=provider,
        signature=SupportTicketClassification,
        dataset=DATASET,
        adapter_format=adapter,
        metric=args.metric,
        instructions=current_prompt,
    )
    _show_result(0, current_prompt, s0, d0)

    # Steps 1..N: propose clearer instructions, then evaluate
    prev_score = s0
    for step in range(1, max(1, args.steps)):
        proposal = propose_instruction_clarify(
            target=SupportTicketClassification.__name__,
            from_text=current_prompt,
            categories=CATEGORIES,
            dataset=DATASET,
        )
        new_prompt = proposal.artifacts.get("instructions", current_prompt)
        rationale = proposal.rationale or ""

        if new_prompt == current_prompt:
            print(f"\n--- Step {step}: No further change proposed ---")
            print("Rationale:", rationale)
            # Re-evaluate anyway to show stability
            s, d = await evaluate_dataset(
                writer=writer,
                run_id="hello_world_run",
                trial_id=f"trial_{step}",
                provider=provider,
                signature=SupportTicketClassification,
                dataset=DATASET,
                adapter_format=adapter,
                metric=args.metric,
                instructions=current_prompt,
            )
            _show_result(step, current_prompt, s, d)
            prev_score = s
            continue

        print(f"\n--- Step {step}: Proposed prompt update ---")
        print("Reason:", rationale)
        print("Before:")
        print(current_prompt)
        print("After:")
        print(new_prompt)

        # Evaluate the proposed prompt
        s, d = await evaluate_dataset(
            writer=writer,
            run_id="hello_world_run",
            trial_id=f"trial_{step}",
            provider=provider,
            signature=SupportTicketClassification,
            dataset=DATASET,
            adapter_format=adapter,
            metric=args.metric,
            instructions=new_prompt,
        )
        _show_result(step, new_prompt, s, d)

        # Update current prompt for next iteration
        current_prompt = new_prompt
        prev_score = s


if __name__ == "__main__":
    asyncio.run(main())
