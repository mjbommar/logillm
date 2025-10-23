"""
ModelOptimizer quickstart: shortlist and compare provider/models via registry.

Run: uv run python examples/simple-optimizers/05_model.py
Requires: one of GEMINI_API_KEY/GOOGLE_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env
"""

import asyncio
import os
from typing import Mapping

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.core.prompts.common import classification_json_instructions
from logillm.optimizers.simple import ModelOptimizer, Objective
from logillm.providers.factory import ProviderFactory
from logillm.providers.credentials import load_dotenv_if_missing


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def choose_baseline_provider():
    gk = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gk:
        return ProviderFactory.create_google(api_key=gk, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash"))
    ok = os.getenv("OPENAI_API_KEY")
    if ok:
        return ProviderFactory.create_openai(api_key=ok, model=os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini"))
    ak = os.getenv("ANTHROPIC_API_KEY")
    if ak:
        return ProviderFactory.create_anthropic(api_key=ak, model=os.getenv("LOGILLM_ANTHROPIC_MODEL", "claude-3-haiku"))
    raise RuntimeError("No provider API key found. Configure your .env.")


def build_provider(cand: Mapping[str, str]):
    prov = (cand.get("provider") or "").lower()
    model = cand.get("model")
    if prov == "openai":
        ok = os.getenv("OPENAI_API_KEY")
        if not ok:
            raise RuntimeError("OPENAI_API_KEY not set; cannot evaluate OpenAI candidate")
        return ProviderFactory.create_openai(api_key=ok, model=model)
    if prov == "anthropic":
        ak = os.getenv("ANTHROPIC_API_KEY")
        if not ak:
            raise RuntimeError("ANTHROPIC_API_KEY not set; cannot evaluate Anthropic candidate")
        return ProviderFactory.create_anthropic(api_key=ak, model=model)
    if prov == "google":
        gk = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not gk:
            raise RuntimeError("GEMINI_API_KEY/GOOGLE_API_KEY not set; cannot evaluate Google candidate")
        return ProviderFactory.create_google(api_key=gk, model=model)
    raise RuntimeError(f"Unsupported provider candidate: {cand}")


async def main() -> None:
    load_dotenv_if_missing()
    provider = choose_baseline_provider()
    opt = ModelOptimizer(provider, SupportTicketClassification, adapter_format=AdapterFormat.JSON, objective=Objective(metric="accuracy"))

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]

    # Auto-shortlist cheap, native-JSON models across providers (cap at 5)
    cands = opt.shortlist(prefer_native_json=True, max_candidates=5, providers=["openai", "anthropic", "google"]) or []
    if not cands:
        raise RuntimeError("No registry candidates found; check registry configuration.")

    instr = classification_json_instructions(["billing", "technical", "account", "general"]) 
    res = await opt.optimize(dataset, instructions=instr, candidates=cands, build_provider=build_provider)

    print("Best score:", round(res.best_score, 4))
    print("Best provider/model:", res.best_config.get("provider"), res.best_config.get("model"))


if __name__ == "__main__":
    asyncio.run(main())
