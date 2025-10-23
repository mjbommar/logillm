import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.pipelines.hparam_sweep import sweep_temperature


class _DummySignature(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_sweep_temperature_pipeline_emits_hparam_mutations(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    # Fake evaluator: score peaks at temp=0.5
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        metric = kwargs.get("metric", "accuracy")
        trial_id = kwargs.get("trial_id", "")
        # Parse temp from trial_id pattern 'trial_temp_0_5'
        score = 0.6
        if "0_5" in trial_id:
            score = 0.9
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock-model"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    dataset = [
        {"text": "Payment failed", "category": "billing"},
        {"text": "App crashes", "category": "technical"},
    ]

    res = await sweep_temperature(
        provider=_DummyProvider(),  # type: ignore[arg-type]
        signature=_DummySignature,
        dataset=dataset,
        adapter_format=AdapterFormat.JSON,
        temperatures=[0.0, 0.5, 1.0],
        instructions="Label the support ticket.",
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )

    assert res["best"]["temperature"] == 0.5

    # Check JSONL contains a hyperparameters mutation
    content = (tmp_path / "optim.jsonl").read_text()
    assert '"type": "hyperparameters"' in content
