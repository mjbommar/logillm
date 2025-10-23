import json

import pytest

from logillm.optimizers.prompt.bootstrapped import BootstrappedPromptOptimizer, BootstrappingConfig
from logillm.optimizers.prompt.instruction import (
    PromptInstructionOptimizer,
    PromptOptimizationConfig,
)

DATASET = [
    {"text": "Payment failed when using my credit card.", "category": "billing"},
    {"text": "App crashes when I tap login.", "category": "bug"},
    {"text": "How do I reset my password?", "category": "support"},
]
CATEGORIES = ["billing", "bug", "support"]


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_prompt_instruction_optimizer_openai(rate_limited_openai_provider, tmp_path):
    provider = rate_limited_openai_provider()
    jsonl = tmp_path / "optim.jsonl"
    cfg = PromptOptimizationConfig(jsonl_path=str(jsonl), max_trials=2)
    opt = PromptInstructionOptimizer(
        provider, signature=_make_sig(), categories=CATEGORIES, config=cfg
    )
    res = await opt.optimize(
        DATASET,
        initial_instructions="Classify the ticket into one of: billing, bug, support. Return JSON {category}.",
    )
    assert isinstance(res.get("best_score"), float)
    assert jsonl.exists()
    # Ensure JSONL contains run start and trial result events
    content = jsonl.read_text().strip().splitlines()
    types = [json.loads(line).get("event_type") for line in content]
    assert any(t and "run_start" in t for t in types)
    assert any(t and "trial_evaluation_result" in t for t in types)


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_bootstrapped_prompt_optimizer_openai(rate_limited_openai_provider, tmp_path):
    provider = rate_limited_openai_provider()
    jsonl = tmp_path / "optim_boot.jsonl"
    cfg = BootstrappingConfig(jsonl_path=str(jsonl), max_trials=2, max_new_examples=2)
    opt = BootstrappedPromptOptimizer(
        provider, signature=_make_sig(), categories=CATEGORIES, config=cfg
    )
    res = await opt.optimize(
        list(DATASET),
        initial_instructions="Classify the ticket into one of: billing, bug, support. Return JSON {category}.",
    )
    assert isinstance(res.get("best_score"), float)
    assert jsonl.exists()


def _make_sig():
    from logillm.core.signatures.base import Signature
    from logillm.core.signatures.fields import Input, Output

    class Ticket(Signature):
        text: str = Input(description="ticket text")
        category: str = Output(description="category")

    return Ticket
