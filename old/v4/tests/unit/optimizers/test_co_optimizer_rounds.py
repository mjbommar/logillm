import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.compose import CoOptimizeConfig, CoOptimizer
from logillm.optimizers.simple import Objective


class _Sig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_co_optimizer_rounds_and_examples_families(monkeypatch: pytest.MonkeyPatch):
    class _Prov:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    import logillm.optimizers.simple.examples as ex
    import logillm.optimizers.simple.hparam as hp
    import logillm.optimizers.simple.instruction as ins

    calls = {"ex": 0, "ins": 0, "hp": 0}

    async def fake_ex_optimize(self, **kwargs):
        calls["ex"] += 1
        # Alternate scores to simulate different families/rounds
        score = 0.55 if calls["ex"] % 2 == 1 else 0.60
        return type("R", (), {"best_score": score, "best_config": {"examples": []}, "trials": []})()

    async def fake_ins_optimize(self, dataset, **kwargs):
        calls["ins"] += 1
        return type(
            "R", (), {"best_score": 0.70, "best_config": {"instructions": "good"}, "trials": []}
        )()

    async def fake_hp_optimize_grid(self, dataset, **kwargs):
        calls["hp"] += 1
        return type(
            "R",
            (),
            {
                "best_score": 0.80,
                "best_config": {"generation_params": {"temperature": 0.0}},
                "trials": [],
            },
        )()

    monkeypatch.setattr(ex.ExampleOptimizer, "optimize", fake_ex_optimize)
    monkeypatch.setattr(ins.InstructionOptimizer, "optimize", fake_ins_optimize)
    monkeypatch.setattr(hp.HyperparameterOptimizer, "optimize_grid", fake_hp_optimize_grid)

    cfg = CoOptimizeConfig(
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        use_examples=True,
        use_instructions=True,
        use_hyperparams=True,
        beam_size=1,
        per_candidate_expansions=1,
        rounds=2,
        early_stopping_patience=0,  # disabled
        examples_strategies=("select:topk", "select:knn"),
    )
    co = CoOptimizer(_Prov(), _Sig, cfg)
    res = await co.optimize(
        dataset=[{"text": "t", "category": "billing"}], instructions="base", categories=["billing"]
    )
    # Two example families per round x 2 rounds = 4 calls
    assert calls["ex"] == 4
    # Instructions/hparams called once per round
    assert calls["ins"] == 2
    assert calls["hp"] == 2
    assert res["generation_params"]["temperature"] == 0.0
