from __future__ import annotations

from typing import Any

from logillm.core.modules import Module
from logillm.core.signatures import BaseSignature, FieldSpec
from logillm.core.types import FieldType, Prediction, Usage
from logillm.optimizers.base import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.pipelines.propose_evaluate import ProposeEvaluateSelectPipeline
from logillm.optimizers.propose.instruction_proposer import InstructionProposer


class InstructionSensitiveModule(Module):
    async def forward(self, **inputs: Any) -> Prediction:
        instr = ""
        sig = getattr(self, "signature", None)
        if sig is not None and getattr(sig, "instructions", None):
            instr = sig.instructions or ""
        answer = "yes" if "yes" in instr.lower() else "no"
        return Prediction(outputs={"answer": answer}, usage=Usage(), success=True)


def _objective() -> Objective:
    return Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )


def test_propose_evaluate_select_pipeline():
    dataset = [{"inputs": {}, "outputs": {"answer": "yes"}}]
    module = InstructionSensitiveModule(
        signature=BaseSignature(
            input_fields={},
            output_fields={
                "answer": FieldSpec(
                    name="answer",
                    field_type=FieldType.OUTPUT,
                    python_type=str,
                    description="",
                    required=True,
                )
            },
            instructions="start",
        ),
        config={},
    )
    objective = _objective()
    proposer = InstructionProposer()
    pipe = ProposeEvaluateSelectPipeline(proposer)
    res = pipe.run(module=module, dataset=dataset, objective=objective, budget=Budget(max_trials=3))
    assert res.best_fitness == 1.0
    assert "yes" in (res.optimized_module.signature.instructions or "").lower()
    assert res.metadata.get("proposals") >= 1
    assert res.metadata.get("proposers") == ["InstructionProposer"]
