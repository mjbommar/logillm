import types

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat, ProviderType
from logillm.optimizers.quickstart import optimize


class _Sig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_optimize_uses_default_provider_candidates_when_keys_present(monkeypatch, tmp_path):
    class _BaselineProvider:
        def __init__(self):
            self.provider_type = type("PT", (), {"value": "openai"})()
            self.model = "gpt-4o-mini"

    # Simulate environment keys
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("GOOGLE_API_KEY", "y")

    # Stub registry.get_latest_models
    import logillm.optimizers.quickstart as qs

    class _Entry:
        def __init__(self, name: str):
            self.model_name = name

    def fake_latest():
        return {
            ProviderType.OPENAI: _Entry("gpt-4.1-mini"),
            ProviderType.GOOGLE: _Entry("gemini-2.5-flash"),
        }

    monkeypatch.setattr(qs, "get_latest_models", fake_latest)

    # Monkeypatch ProviderFactory.create_* to return light providers
    import logillm.optimizers.quickstart as qs

    def mkprov(name: str, model: str):
        p = types.SimpleNamespace()
        p.provider_type = type("PT", (), {"value": name})()
        p.model = model
        return p

    monkeypatch.setattr(
        qs.ProviderFactory,
        "create_openai",
        staticmethod(lambda **kw: mkprov("openai", kw.get("model", ""))),
    )
    monkeypatch.setattr(
        qs.ProviderFactory,
        "create_google",
        staticmethod(lambda **kw: mkprov("google", kw.get("model", ""))),
    )

    # Monkeypatch evaluator to avoid network and prefer google trial
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        metric = kwargs.get("metric", "accuracy")
        trial_id = kwargs.get("trial_id", "")
        score = 0.6
        if "trial_provider_google" in trial_id:
            score = 0.9
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    res = await optimize(
        provider=_BaselineProvider(),
        signature=_Sig,
        dataset=[{"text": "a", "category": "x"}],
        instructions="Label",
        adapter_format=AdapterFormat.JSON,
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )

    # We expect provider compare stage to have run and chosen google
    assert res["best"].get("trial_id", "").startswith("trial_provider_google")
    content = (tmp_path / "optim.jsonl").read_text()
    assert "optimization_run_start" in content
    assert "trial_start" in content
    assert "optimization_run_end" in content
