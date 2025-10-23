
import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.pipelines.core import SequentialPipeline
from logillm.optimizers.pipelines.stages import (
    make_stage_adapter_compare,
    make_stage_provider_compare,
)


class _DummySignature(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_stage_adapter_compare_selects_best(tmp_path, monkeypatch: pytest.MonkeyPatch):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    # Monkeypatch evaluate_dataset to prefer JSON over CHAT
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(*, adapter_format: AdapterFormat, **kwargs):  # type: ignore[no-redef]
        metric = kwargs.get("metric", "accuracy")
        score = 0.8 if adapter_format == AdapterFormat.JSON else 0.6
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    stage = make_stage_adapter_compare(
        provider=_DummyProvider(),
        signature=_DummySignature,
        dataset=[{"text": "a", "category": "x"}],
        base_adapter=AdapterFormat.CHAT,
        other_adapters=[AdapterFormat.JSON],
        metric="accuracy",
        instructions="Label.",
    )
    pipe = SequentialPipeline([stage], jsonl_path=str(tmp_path / "optim.jsonl"))
    res = await pipe.run(context={})
    assert res["best"]["adapter"] == AdapterFormat.JSON.value


@pytest.mark.asyncio
async def test_stage_provider_compare_selects_best(tmp_path, monkeypatch: pytest.MonkeyPatch):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "openai"})()
        model = "gpt-4o-mini"

    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):  # type: ignore[no-redef]
        metric = kwargs.get("metric", "accuracy")
        trial_id = kwargs.get("trial_id", "")
        score = 0.6
        if "google_gemini" in trial_id:
            score = 0.85
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    def builder(spec):  # noqa: ANN001
        # Only the trial_id string matters for fake_eval
        class _P:
            def __init__(self, provider_value: str, model: str):
                self.provider_type = type("PT", (), {"value": provider_value})()
                self.model = model

        return _P(spec.get("provider", ""), spec.get("model", ""))

    stage = make_stage_provider_compare(
        baseline_provider=_DummyProvider(),
        signature=_DummySignature,
        dataset=[{"text": "a", "category": "x"}],
        adapter_format=AdapterFormat.JSON,
        candidates=[{"provider": "google", "model": "gemini-2.5-flash"}],
        metric="accuracy",
        instructions="Label.",
        build_provider=builder,
    )
    pipe = SequentialPipeline([stage], jsonl_path=str(tmp_path / "optim.jsonl"))
    res = await pipe.run(context={})
    assert res["best"]["provider"] == "google"
