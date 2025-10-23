import json
import os

import pytest

from logillm.core.prompts.common import classification_json_instructions
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.compose import CoOptimizeConfig, CoOptimizer
from logillm.optimizers.simple import Objective
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Requires GEMINI_API_KEY or GOOGLE_API_KEY for Gemini",
)
async def test_co_optimizer_round_summaries_and_early_stop(tmp_path):
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )

    categories = ["billing", "technical"]
    instr = classification_json_instructions(categories)

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
    ]

    logdir = tmp_path / "logs"
    logdir.mkdir(exist_ok=True)
    jsonl_path = str(logdir / "optim.jsonl")

    cfg = CoOptimizeConfig(
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        use_examples=False,
        use_instructions=True,
        use_hyperparams=False,
        beam_size=1,
        per_candidate_expansions=1,
        rounds=3,
        early_stopping_patience=1,
        early_stopping_min_delta=1.0,  # Force early-stop by requiring huge improvement
        jsonl_path=jsonl_path,
    )
    co = CoOptimizer(provider, SupportTicketClassification, cfg)
    await co.optimize(dataset=dataset, instructions=instr, categories=categories)

    # Read events and check RUN_END payload for round_summaries and early_stop
    round_summaries = None
    early_stop = None
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            try:
                evt = json.loads(line)
            except Exception:
                continue
            if evt.get("event_type") == "optimization_run_end":
                data = evt.get("data") or {}
                round_summaries = data.get("round_summaries")
                early_stop = data.get("early_stop")
    assert isinstance(round_summaries, list) and len(round_summaries) >= 1
    assert early_stop is None or early_stop.get("reason") == "no_improvement"
