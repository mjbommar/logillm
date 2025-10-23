"""
Act + Retry Demo (minimal)

Wrap an Act tool call with the Retry module. Optionally simulate initial
failures to demonstrate backoff.

Usage:
  export OPENAI_API_KEY=your_key
  uv run python examples/act_with_retry_demo.py --text "Your text" --fail-first 1
"""

from __future__ import annotations

import os
import argparse
import asyncio

from logillm.core.modules.act import Act
from logillm.core.modules.retry import Retry, RetryPolicy
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.providers.factory import ProviderFactory
from logillm.exceptions import RateLimitError


class SummarizeSig(Signature):
    instructions: str = "Summarize in 2–3 sentences."
    text: str = Input(description="Text to summarize")
    summary: str = Output(description="Short summary")


def provider_from_env():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY")
    return ProviderFactory.create_openai(api_key=api_key, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


async def llm_summarize(text: str) -> str:
    pred = await provider.predict(SummarizeSig, text=text)
    if not getattr(pred, "success", False):
        raise RuntimeError(pred.error or "model error")
    return (pred.outputs or {}).get("summary", "")


async def main() -> int:
    ap = argparse.ArgumentParser(description="Act + Retry demo")
    ap.add_argument("--text", required=True)
    ap.add_argument("--fail-first", type=int, default=1, help="Simulate N rate limits before success")
    args = ap.parse_args()

    global provider
    provider = provider_from_env()
    act = Act()
    act.register_function_as_tool("llm_summarize", llm_summarize, "Summarize via OpenAI", {"text": {"required": True}})

    retry = Retry(config=RetryPolicy.network_resilient())
    state = {"count": 0}

    async def run_action():
        state["count"] += 1
        if state["count"] <= max(0, args.fail_first):
            raise RateLimitError(f"Simulated rate limit on attempt {state['count']}")
        res = await act.execute_action("summarize", {"text": args.text}, "llm_summarize")
        if not res.success:
            raise RuntimeError(res.error or "act error")
        return res.output

    try:
        output = await retry.execute_with_retry(run_action)
        print("Summary:\n" + output)
    except Exception as e:
        print("Failed after retries:", str(e))

    # Show attempts
    attempts = retry.get_attempts_history()
    if attempts:
        print("\nAttempts:")
        for a in attempts:
            print(f"  {a.attempt_number}: {a.error_type} wait={a.wait_time:.2f}s recoverable={a.recoverable}")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

