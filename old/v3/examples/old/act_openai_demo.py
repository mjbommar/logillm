"""
Minimal Act demo: register a local tool and an OpenAI-backed tool, then run both.
"""

from __future__ import annotations

import os
import argparse
import asyncio

from logillm.core.modules.act import Act
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.providers.factory import ProviderFactory


class SummarizeSig(Signature):
    instructions: str = "You write concise summaries (3-5 sentences)."
    text: str = Input(description="Text to summarize")
    summary: str = Output(description="Concise summary")


def provider_from_env():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY")
    return ProviderFactory.create_openai(api_key=api_key, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


async def llm_summarize(text: str) -> str:
    pred = await provider.predict(SummarizeSig, text=text)
    if getattr(pred, "success", False) is not True:
        raise RuntimeError(pred.error or "model error")
    return (pred.outputs or {}).get("summary", "")


def word_count(text: str) -> int:
    return len(text.split())


async def main() -> int:
    ap = argparse.ArgumentParser(description="Minimal Act demo")
    ap.add_argument("--text", required=True, help="Text to process")
    args = ap.parse_args()

    global provider
    provider = provider_from_env()
    act = Act()

    act.register_function_as_tool("word_count", word_count, "Count words", {"text": {"required": True}})
    act.register_function_as_tool("llm_summarize", llm_summarize, "Summarize via OpenAI", {"text": {"required": True}})

    wc = await act.execute_action("count words", {"text": args.text}, "word_count")
    sm = await act.execute_action("summarize", {"text": args.text}, "llm_summarize")

    print(f"Words: {wc.output if wc.success else 'error'}")
    print("\nSummary:\n" + (sm.output if sm.success else f"error: {sm.error}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

