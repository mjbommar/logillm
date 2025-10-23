import types

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.quickstart import optimize


class _Sig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_optimize_recipe_uses_best_trial_provider(monkeypatch, tmp_path):
    # Baseline provider (openai)
    class _BaselineProvider:
        def __init__(self):
            self.provider_type = type("PT", (), {"value": "openai"})()
            self.model = "gpt-4o-mini"

    # Make optimize auto-propose google candidate and prefer it in scoring
    import logillm.optimizers.quickstart as qs

    class _Entry:
        def __init__(self, name: str):
            self.model_name = name

    def fake_latest():
        from logillm.core.types import ProviderType

        return {
            ProviderType.OPENAI: _Entry("gpt-4.1-mini"),
            ProviderType.GOOGLE: _Entry("gemini-2.5-flash"),
        }

    monkeypatch.setattr(qs, "get_latest_models", fake_latest)

    # Pretend both keys present; stub ProviderFactory
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("GOOGLE_API_KEY", "y")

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

    # Evaluator prefers the google trial
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        metric = kwargs.get("metric", "accuracy")
        trial_id = kwargs.get("trial_id", "")
        score = 0.6
        if "trial_provider_google" in trial_id:
            score = 0.9
        # Include provider info in details (what optimize reads for recipe)
        if "trial_provider_google" in trial_id:
            prov = {"provider": "google", "model": "gemini-2.5-flash"}
        else:
            prov = {"provider": "openai", "model": "gpt-4.1-mini"}
        return score, {"metrics": {metric: score}, "provider": prov, "generation_params": {}}

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    res = await optimize(
        provider=_BaselineProvider(),
        signature=_Sig,
        dataset=[{"text": "a", "category": "x"}],
        instructions="Label",
        adapter_format=AdapterFormat.JSON,
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )

    recipe = res.get("reproduce_recipe", {})
    assert recipe.get("provider") == "google"
    assert recipe.get("model") == "gemini-2.5-flash"
