from pathlib import Path

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.simple import (
    AdapterOptimizer,
    HyperparameterOptimizer,
    ModelOptimizer,
    Objective,
)


class _Sig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_hparam_optimizer_grid_normalization(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    class _Prov:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    import logillm.optimizers.pipelines.hparam_search as hp

    async def fake_grid(**kwargs):
        metric = kwargs.get("metric", "accuracy")
        return {
            "run_id": "runX",
            "trials": [
                {
                    "trial_id": "b0",
                    "details": {"metrics": {metric: 0.6}, "usage": {"total_cost": 1.0}},
                    "params": {"temperature": 0.0},
                },
                {
                    "trial_id": "g1",
                    "details": {"metrics": {metric: 0.7}, "usage": {"total_cost": 0.5}},
                    "params": {"temperature": 0.3},
                },
            ],
        }

    monkeypatch.setattr(hp, "search_grid", fake_grid)

    opt = HyperparameterOptimizer(
        _Prov(),
        _Sig,
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )
    res = await opt.optimize_grid(
        [{"text": "x", "category": "billing"}], param_grid={"temperature": [0.0, 0.3]}
    )
    assert res.best_config["generation_params"]["temperature"] == 0.3


@pytest.mark.asyncio
async def test_adapter_optimizer_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    class _Prov:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    import logillm.optimizers.pipelines.adapter_compare as ac

    async def fake_compare(**kwargs):
        return {
            "trials": [
                {
                    "trial_id": "a_json",
                    "adapter": "json",
                    "details": {"metrics": {"accuracy": 0.65}, "usage": {"total_cost": 0.2}},
                },
                {
                    "trial_id": "a_chat",
                    "adapter": "chat",
                    "details": {"metrics": {"accuracy": 0.7}, "usage": {"total_cost": 0.2}},
                },
            ]
        }

    monkeypatch.setattr(ac, "compare_adapters", fake_compare)

    opt = AdapterOptimizer(
        _Prov(),
        _Sig,
        objective=Objective(metric="accuracy"),
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )
    res = await opt.optimize(
        [{"text": "x", "category": "billing"}],
        base_adapter=AdapterFormat.JSON,
        other_adapters=[AdapterFormat.CHAT],
        instructions="Label",
    )
    assert res.best_config["adapter"] == "chat"


@pytest.mark.asyncio
async def test_model_optimizer_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    class _Prov:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    import logillm.optimizers.pipelines.provider_compare as pc

    async def fake_compare(**kwargs):
        return {
            "trials": [
                {
                    "trial_id": "p1",
                    "provider": "openai",
                    "model": "gpt-4o",
                    "details": {"metrics": {"accuracy": 0.66}, "usage": {"total_cost": 0.3}},
                },
                {
                    "trial_id": "p2",
                    "provider": "anthropic",
                    "model": "claude-3-haiku",
                    "details": {"metrics": {"accuracy": 0.71}, "usage": {"total_cost": 0.3}},
                },
            ]
        }

    monkeypatch.setattr(pc, "compare_providers", fake_compare)

    opt = ModelOptimizer(
        _Prov(),
        _Sig,
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )
    res = await opt.optimize(
        [{"text": "x", "category": "billing"}],
        instructions="Label",
        candidates=[
            {"provider": "openai", "model": "gpt-4o"},
            {"provider": "anthropic", "model": "claude-3-haiku"},
        ],
    )
    assert res.best_config["provider"] == "anthropic"
    assert res.best_config["model"] == "claude-3-haiku"
