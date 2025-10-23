import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.pipelines.provider_compare import compare_providers


class _DummySignature(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_compare_providers_emits_provider_mutations_and_selects_best(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "openai"})()
        model = "gpt-4.1-nano"

    # Fake evaluator: prefer google:gemini-2.5-flash over openai:... for this test
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        metric = kwargs.get("metric", "accuracy")
        trial_id = kwargs.get("trial_id", "")
        score = 0.6
        if "google_gemini-2.5-flash" in trial_id or "gemini-2.5-flash" in trial_id:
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

    # A simple builder that names trial_ids to reflect provider/model for deterministic scoring
    def builder(spec):  # noqa: ANN001
        class _Prov:
            def __init__(self, provider_value: str, model: str):
                self.provider_type = type("PT", (), {"value": provider_value})()
                self.model = model

        return _Prov(spec.get("provider", ""), spec.get("model", ""))

    res = await compare_providers(
        provider=_DummyProvider(),  # baseline
        signature=_DummySignature,
        dataset=dataset,
        adapter_format=AdapterFormat.JSON,
        instructions="Label the support ticket.",
        candidates=[
            {"provider": "openai", "model": "gpt-4.1-mini"},
            {"provider": "google", "model": "gemini-2.5-flash"},
        ],
        jsonl_path=str(tmp_path / "optim.jsonl"),
        build_provider=builder,
    )

    assert res["best"]["provider"] == "google"
    assert res["best"]["model"] == "gemini-2.5-flash"

    # JSONL must include a provider_model mutation
    content = (tmp_path / "optim.jsonl").read_text()
    assert '"type": "provider_model"' in content
