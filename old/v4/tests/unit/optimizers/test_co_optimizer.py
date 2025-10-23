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
async def test_co_optimizer_sequence(monkeypatch: pytest.MonkeyPatch):
    class _Prov:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    # Monkeypatch the simple optimizers to avoid network calls
    import logillm.optimizers.simple.examples as ex
    import logillm.optimizers.simple.hparam as hp
    import logillm.optimizers.simple.instruction as ins

    async def fake_ex_optimize(self, **kwargs):
        Trial = type("T", (), {})
        t1 = type(
            "Trial",
            (),
            {
                "score": 0.55,
                "config": {
                    "examples": [{"input": {"text": "a"}, "output": {"category": "billing"}}]
                },
            },
        )()
        t2 = type(
            "Trial",
            (),
            {
                "score": 0.60,
                "config": {
                    "examples": [{"input": {"text": "b"}, "output": {"category": "technical"}}]
                },
            },
        )()
        return type("R", (), {"best_score": 0.60, "best_config": t2.config, "trials": [t2, t1]})()

    async def fake_ins_optimize(self, dataset, **kwargs):
        t1 = type("Trial", (), {"score": 0.65, "config": {"instructions": "better"}})()
        t2 = type("Trial", (), {"score": 0.70, "config": {"instructions": "good"}})()
        return type("R", (), {"best_score": 0.7, "best_config": t2.config, "trials": [t2, t1]})()

    async def fake_hp_optimize_grid(self, dataset, **kwargs):
        t1 = type(
            "Trial", (), {"score": 0.75, "config": {"generation_params": {"temperature": 0.3}}}
        )()
        t2 = type(
            "Trial", (), {"score": 0.80, "config": {"generation_params": {"temperature": 0.0}}}
        )()
        return type("R", (), {"best_score": 0.8, "best_config": t2.config, "trials": [t2, t1]})()

    monkeypatch.setattr(ex.ExampleOptimizer, "optimize", fake_ex_optimize)
    monkeypatch.setattr(ins.InstructionOptimizer, "optimize", fake_ins_optimize)
    monkeypatch.setattr(hp.HyperparameterOptimizer, "optimize_grid", fake_hp_optimize_grid)

    cfg = CoOptimizeConfig(
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy"),
        use_examples=True,
        use_instructions=True,
        use_hyperparams=True,
        beam_size=2,
        per_candidate_expansions=2,
    )
    co = CoOptimizer(_Prov(), _Sig, cfg)
    res = await co.optimize(
        dataset=[{"text": "t", "category": "billing"}], instructions="base", categories=["billing"]
    )
    assert res["scores"]["hyperparams"] >= 0.8
    assert res["instructions"] == "good"
    assert res["generation_params"]["temperature"] == 0.0
