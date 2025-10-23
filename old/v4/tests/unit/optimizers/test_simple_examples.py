from pathlib import Path

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.simple import ExampleOptimizer, Objective


class _DummySig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_example_optimizer_topk_improves_over_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Dummy provider
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    # Monkeypatch evaluator to simulate demos helping
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        examples = kwargs.get("examples") or []
        metric = kwargs.get("metric", "accuracy")
        score = 0.5 if not examples else min(1.0, 0.6 + 0.05 * len(examples))
        return score, {
            "metrics": {metric: score},
            "usage": {"total_cost": 0.0},
            "provider": {"provider": "mock", "model": "mock-model"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval)

    opt = ExampleOptimizer(
        _DummyProvider(),
        _DummySig,
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )

    train_pool = [
        {"text": "Payment failed at checkout", "category": "billing", "score": 0.9},
        {"text": "App crashes on upload", "category": "technical", "score": 0.8},
        {"text": "Forgot my password", "category": "account", "score": 0.7},
        {"text": "How to contact support?", "category": "general", "score": 0.6},
    ]
    dev = [
        {"text": "Charge on card wrongly added", "category": "billing"},
        {"text": "Upload fails with error 500", "category": "technical"},
    ]

    res = await opt.optimize(
        train_pool=train_pool,
        dev_set=dev,
        K=3,
        strategy="select",
        proposal_strategy="topk",
        instructions="Classify ticket.",
    )

    assert res.best_score >= 0.6
    assert isinstance(res.best_config.get("examples"), list)
    assert len(res.best_config["examples"]) == 3
