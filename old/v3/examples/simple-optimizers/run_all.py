"""
Run all five simple optimizers sequentially and print a summary.

Run: uv run python examples/simple-optimizers/run_all.py
"""

import asyncio
import os

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.core.prompts.common import classification_json_instructions
from logillm.optimizers.simple import (
    ExampleOptimizer,
    InstructionOptimizer,
    HyperparameterOptimizer,
    AdapterOptimizer,
    ModelOptimizer,
    Objective,
)
from logillm.providers.credentials import load_dotenv_if_missing
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def choose_provider():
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


def build_provider(cand: dict[str, str]):
    prov = (cand.get("provider") or "").lower()
    model = cand.get("model")
    if prov == "openai":
        return ProviderFactory.create_openai(api_key=os.getenv("OPENAI_API_KEY"), model=model)
    if prov == "anthropic":
        return ProviderFactory.create_anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), model=model)
    if prov == "google":
        gk = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return ProviderFactory.create_google(api_key=gk, model=model)
    raise RuntimeError(f"Unsupported provider candidate: {cand}")


async def main() -> None:
    load_dotenv_if_missing()
    provider = choose_provider()
    categories = ["billing", "technical", "account", "general"]
    instr = classification_json_instructions(categories)
    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
        {"text": "Forgot my password.", "category": "account"},
        {"text": "Do you have a phone number?", "category": "general"},
    ]

    print("\n== ExampleOptimizer ==")
    ex = ExampleOptimizer(provider, SupportTicketClassification, adapter_format=AdapterFormat.JSON, objective=Objective(metric="accuracy"))
    train_pool = [
        {"text": "Payment failed at checkout.", "category": "billing", "score": 0.9},
        {"text": "App crashes on upload.", "category": "technical", "score": 0.8},
        {"text": "Forgot my password.", "category": "account", "score": 0.7},
        {"text": "Do you have a phone number?", "category": "general", "score": 0.6},
    ]
    res_ex = await ex.optimize(train_pool=train_pool, dev_set=dataset, K=3, strategy="select", proposal_strategy="topk", instructions=instr)
    print("score:", round(res_ex.best_score, 4), "examples:", len(res_ex.best_config.get("examples", [])))

    print("\n== InstructionOptimizer ==")
    ins = InstructionOptimizer(provider, SupportTicketClassification, categories=categories, adapter_format=AdapterFormat.JSON, objective=Objective(metric="accuracy"))
    res_ins = await ins.optimize(dataset, initial_instructions=instr)
    print("score:", round(res_ins.best_score, 4))

    print("\n== HyperparameterOptimizer ==")
    hp = HyperparameterOptimizer(provider, SupportTicketClassification, adapter_format=AdapterFormat.JSON, objective=Objective(metric="accuracy"))
    res_hp = await hp.optimize_grid(dataset, param_grid={"temperature": [0.0, 0.3]}, base_params={"max_tokens": 256}, instructions=instr)
    print("score:", round(res_hp.best_score, 4), "params:", res_hp.best_config.get("generation_params"))

    print("\n== AdapterOptimizer ==")
    ad = AdapterOptimizer(provider, SupportTicketClassification, objective=Objective(metric="accuracy"))
    res_ad = await ad.optimize(dataset, base_adapter=AdapterFormat.JSON, other_adapters=[AdapterFormat.CHAT], instructions=instr)
    print("score:", round(res_ad.best_score, 4), "adapter:", res_ad.best_config.get("adapter"))

    print("\n== ModelOptimizer ==")
    mo = ModelOptimizer(provider, SupportTicketClassification, adapter_format=AdapterFormat.JSON, objective=Objective(metric="accuracy"))
    cands = mo.shortlist(prefer_native_json=True, max_candidates=4, providers=["openai", "anthropic", "google"]) or []
    res_mo = await mo.optimize(dataset, instructions=instr, candidates=cands, build_provider=build_provider)
    print("score:", round(res_mo.best_score, 4), "provider/model:", res_mo.best_config.get("provider"), res_mo.best_config.get("model"))


if __name__ == "__main__":
    asyncio.run(main())

