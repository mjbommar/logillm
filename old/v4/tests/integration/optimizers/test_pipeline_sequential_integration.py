import os

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.evaluate.dataset import evaluate_dataset
from logillm.optimizers.observability import OptimizationEvent, OptimizationEventType
from logillm.optimizers.pipelines.core import SequentialPipeline
from logillm.providers.factory import ProviderFactory


class SupportTicketClassification(Signature):
    text: str = Input(description="Support ticket text")
    category: str = Output(description="Category label")


def _get_provider():
    # Prefer Google Gemini if key available, else OpenAI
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
async def test_sequential_pipeline_live_eval(tmp_path):
    provider = _get_provider()
    jsonl_path = str(tmp_path / "optim.jsonl")

    dataset = [
        {"text": "Payment failed at checkout.", "category": "billing"},
        {"text": "App crashes on upload.", "category": "technical"},
    ]

    async def baseline_stage(ctx):  # noqa: ANN001
        # Stages receive writer/run_id from pipeline context
        writer = ctx["writer"]
        run_id = ctx["run_id"]
        trial_id = "trial_baseline"
        # Emit trial lifecycle events
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={"proposed_by": "baseline", "changes": []},
            )
        )
        score, details = await evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=provider,
            signature=SupportTicketClassification,
            dataset=dataset,
            adapter_format=AdapterFormat.JSON,
            metric="accuracy",
            instructions="Label the support ticket with one of: billing, technical.",
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=trial_id,
                data={"metrics": details.get("metrics", {}), "fitness": score},
            )
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=trial_id,
                data={"status": "completed"},
            )
        )
        return {
            "best": {"score": score, "trial_id": trial_id},
            "trials": [{"trial_id": trial_id, "score": score, "details": details}],
        }

    async def temp_candidate_stage(ctx):  # noqa: ANN001
        writer = ctx["writer"]
        run_id = ctx["run_id"]
        trial_id = "trial_temp_0_2"
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={
                    "proposed_by": "hparam.temp",
                    "changes": [
                        {
                            "type": "hyperparameters",
                            "target": "generation",
                            "to_value": {"temperature": 0.2},
                        }
                    ],
                },
            )
        )
        score, details = await evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=provider,
            signature=SupportTicketClassification,
            dataset=dataset,
            adapter_format=AdapterFormat.JSON,
            metric="accuracy",
            instructions="Label the support ticket with one of: billing, technical.",
            generation_params={"temperature": 0.2},
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=trial_id,
                data={"metrics": details.get("metrics", {}), "fitness": score},
            )
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=trial_id,
                data={"status": "completed"},
            )
        )
        return {
            "best": {"score": score, "trial_id": trial_id},
            "trials": [{"trial_id": trial_id, "score": score, "details": details}],
        }

    pipe = SequentialPipeline([baseline_stage, temp_candidate_stage], jsonl_path=jsonl_path)
    res = await pipe.run(context={})

    assert isinstance(res.get("best"), dict)
    assert isinstance(res.get("trials"), list)
    # Confirm JSONL captures run + trial events
    content = (tmp_path / "optim.jsonl").read_text()
    assert "optimization_run_start" in content
    assert "trial_start" in content
    assert "optimization_run_end" in content
