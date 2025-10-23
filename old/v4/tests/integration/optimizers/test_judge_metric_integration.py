import os

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.evaluate import dataset as _eval_mod
from logillm.optimizers.observability import OptimizationJSONLWriter
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Requires GEMINI_API_KEY or GOOGLE_API_KEY for Gemini",
)
async def test_judge_metric_end_to_end():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    provider = ProviderFactory.create_google(
        api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
    )

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
    ]
    writer = OptimizationJSONLWriter("logs/optim.jsonl")

    # Use judge metric to evaluate predictions vs references using an LLM-as-judge.
    score, details = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id="run_judge_test",
        trial_id="trial_judge_test",
        provider=provider,
        signature=SupportTicketClassification,
        dataset=dataset,
        adapter_format=AdapterFormat.JSON,
        metric="judge_score",
        instructions=(
            "You are a classifier. Choose exactly one category from: billing, technical."
            " Return only JSON {category}."
        ),
        use_cache=True,
    )
    assert isinstance(score, float)
    assert "judge_score" in (details.get("metrics") or {})
