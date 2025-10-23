import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.pipelines.adapter_compare import compare_adapters


class _DummySignature(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_compare_adapters_emits_adapter_mutations_and_picks_best(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    # Fake evaluator: JSON outperforms CHAT
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(*, adapter_format: AdapterFormat, **kwargs):
        metric = kwargs.get("metric", "accuracy")
        score = 0.7 if adapter_format == AdapterFormat.JSON else 0.5
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock-model"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    dataset = [
        {"text": "Payment failed", "category": "billing"},
        {"text": "App crashes", "category": "technical"},
    ]

    res = await compare_adapters(
        provider=_DummyProvider(),  # type: ignore[arg-type]
        signature=_DummySignature,
        dataset=dataset,
        base_adapter=AdapterFormat.CHAT,
        other_adapters=[AdapterFormat.JSON],
        instructions="Label the support ticket.",
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )

    assert res["best"]["adapter"] == AdapterFormat.JSON.value

    # JSONL must include an adapter_format mutation
    content = (tmp_path / "optim.jsonl").read_text()
    assert '"type": "adapter_format"' in content
