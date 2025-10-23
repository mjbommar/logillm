import os

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.pipelines.core import SequentialPipeline
from logillm.optimizers.pipelines.stages import make_stage_adapter_compare, make_stage_baseline
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def _get_provider():
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return ProviderFactory.create_google(
            api_key=api_key, model=os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.5-flash")
        )
    if os.getenv("OPENAI_API_KEY"):
        return ProviderFactory.create_openai(
            api_key=os.getenv("OPENAI_API_KEY"),
            model=os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini"),
        )
    return None


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.skipif(
    _get_provider() is None, reason="Requires GEMINI_API_KEY/GOOGLE_API_KEY or OPENAI_API_KEY"
)
async def test_pipeline_stages_adapter_live(tmp_path):
    provider = _get_provider()
    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
    ]

    baseline = make_stage_baseline(
        provider=provider,
        signature=SupportTicketClassification,
        dataset=dataset,
        adapter_format=AdapterFormat.JSON,
        metric="accuracy",
        instructions="Label the support ticket with one of: billing, technical.",
    )
    compare = make_stage_adapter_compare(
        provider=provider,
        signature=SupportTicketClassification,
        dataset=dataset,
        base_adapter=AdapterFormat.CHAT,
        other_adapters=[AdapterFormat.JSON],
        metric="accuracy",
        instructions="Label the support ticket with one of: billing, technical.",
    )

    pipe = SequentialPipeline([baseline, compare], jsonl_path=str(tmp_path / "optim.jsonl"))
    res = await pipe.run(context={})

    assert isinstance(res.get("best"), dict)
    content = (tmp_path / "optim.jsonl").read_text()
    assert "optimization_run_start" in content
    assert "trial_start" in content
    assert "optimization_run_end" in content
