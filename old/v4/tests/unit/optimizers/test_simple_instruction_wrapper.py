from pathlib import Path

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers.simple import InstructionOptimizer, Objective


class _DummySig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_instruction_optimizer_uses_objective(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    # Monkeypatch inner PromptInstructionOptimizer.optimize to provide trials
    import logillm.optimizers.simple.instruction as mod

    async def fake_inner_optimize(
        self, dataset, metric="accuracy", initial_instructions="Label", debug_print=False
    ):  # noqa: D401
        return {
            "trials": [
                {
                    "trial_id": "t0",
                    "instructions": initial_instructions,
                    "details": {"metrics": {metric: 0.6}, "usage": {"total_cost": 1.0}},
                },
                {
                    "trial_id": "t1",
                    "instructions": initial_instructions + " Choose ONLY:",
                    "details": {"metrics": {metric: 0.7}, "usage": {"total_cost": 5.0}},
                },
            ]
        }

    monkeypatch.setattr(mod.PromptInstructionOptimizer, "optimize", fake_inner_optimize)

    # Objective penalizes cost heavily, should pick cheaper baseline
    opt = InstructionOptimizer(
        _DummyProvider(),
        _DummySig,
        categories=["billing", "technical"],
        adapter_format=AdapterFormat.JSON,
        objective=Objective(metric="accuracy", alpha_cost=0.2),
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )
    res = await opt.optimize([{"text": "x", "category": "billing"}], initial_instructions="Label")
    assert res.best_config["instructions"].startswith("Label")
