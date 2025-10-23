"""
Retry + OpenAI Demo

This example shows how to use the Retry module to wrap a real
OpenAI provider call. It intentionally simulates a few retryable
failures first (RateLimitError), then performs a real LLM request.

Usage:
  export OPENAI_API_KEY=your_key
  uv run python examples/retry_openai_demo.py \
    --question "What's a robust commit message format?" \
    --fail-first 2 --policy network
"""

from __future__ import annotations

import argparse
import os
import asyncio
from typing import Any

from pydantic import BaseModel

from logillm.providers.factory import ProviderFactory
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.modules.retry import Retry, RetryPolicy, RetryConfig
from logillm.exceptions import RateLimitError


class QuickAnswer(Signature):
    """Simple signature: answer a question concisely."""

    instructions: str = (
        "You are a concise, helpful assistant. Answer in 2–3 sentences."
    )

    question: str = Input(description="Question to answer concisely")
    answer: str = Output(description="Short, focused answer (2–3 sentences)")


def build_provider_from_env():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: OPENAI_API_KEY environment variable is not set.")

    return ProviderFactory.create_openai(
        api_key=api_key,
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description="Retry + OpenAI demo")
    parser.add_argument(
        "--question",
        default="What are good practices for writing git commit messages?",
        help="Question to ask the model",
    )
    parser.add_argument(
        "--fail-first",
        type=int,
        default=int(os.environ.get("RETRY_FAIL_FIRST", "2")),
        help="Simulate N initial retryable failures before success",
    )
    parser.add_argument(
        "--policy",
        choices=["aggressive", "conservative", "network"],
        default="network",
        help="Retry policy to use",
    )

    args = parser.parse_args()

    # Build provider
    provider = build_provider_from_env()

    # Choose a retry policy
    if args.policy == "aggressive":
        retry_config: RetryConfig = RetryPolicy.aggressive()
    elif args.policy == "conservative":
        retry_config = RetryPolicy.conservative()
    else:
        retry_config = RetryPolicy.network_resilient()

    retry = Retry(config=retry_config)

    # Simulate transient failures on first N attempts, then call the real provider
    attempt_state = {"count": 0}

    async def flaky_model_call(question: str) -> BaseModel:
        attempt_state["count"] += 1
        if attempt_state["count"] <= max(0, args.fail_first):
            # Simulate a retryable provider error
            raise RateLimitError(
                f"Simulated rate limit on attempt {attempt_state['count']}"
            )

        # Real call after simulated failures
        system_prompt = (
            "You are a concise, practical assistant. Keep answers to 2–3 sentences."
        )
        prediction = await provider.predict(
            QuickAnswer,
            question=question,
            system_prompt=system_prompt,
        )

        if getattr(prediction, "success", False) is not True:
            # Non-retryable by name, but will propagate to Retry to decide
            raise RuntimeError(f"Model error: {prediction.error}")

        return prediction

    try:
        prediction = await retry.execute_with_retry(flaky_model_call, args.question)
    except Exception as e:
        print("Execution failed after retries:", str(e))
        print("\nRetry attempts:")
        for att in retry.get_attempts_history():
            print(
                f"  Attempt {att.attempt_number}: {att.error_type} "
                f"– wait {att.wait_time:.2f}s – recoverable={att.recoverable}"
            )
        print("\nRetry stats:")
        print(retry.get_retry_statistics())
        return 2

    # Success
    outputs: dict[str, Any] = prediction.outputs or {}
    answer = outputs.get("answer", "<no answer>")

    print("\nAnswer:\n" + answer)

    # Show usage if available
    usage = getattr(prediction, "usage", None)
    if usage:
        print("\n--- Usage ---")
        print(f"Prompt tokens: {getattr(usage, 'prompt_tokens', 0)}")
        print(f"Completion tokens: {getattr(usage, 'completion_tokens', 0)}")
        print(f"Total tokens: {getattr(usage, 'total_tokens', 0)}")

    # Print retry details
    if retry.get_attempts_history():
        print("\n--- Retry Attempts ---")
        for att in retry.get_attempts_history():
            print(
                f"Attempt {att.attempt_number}: {att.error_type} – "
                f"waited {att.wait_time:.2f}s – recoverable={att.recoverable}"
            )

        print("\n--- Retry Stats ---")
        print(retry.get_retry_statistics())

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

