from __future__ import annotations

from typing import Any

from logillm.core.modules import Module
from logillm.core.signatures import BaseSignature, FieldSpec
from logillm.core.types import FieldType, Prediction, Usage
from logillm.optimizers.base import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.prompt.prompt_template_tuner import PromptTemplateTuner
from logillm.optimizers.pipelines import BranchingOptimizationPipeline


class InstructionSensitiveModule(Module):
    async def forward(self, **inputs: Any) -> Prediction:
        instr = getattr(self.signature, "instructions", "") or ""
        answer = "yes" if "yes" in instr.lower() else "no"
        return Prediction(outputs={"answer": answer}, usage=Usage(), success=True)


def _objective() -> Objective:
    return Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )


def test_branch_pipeline_picks_best():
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
    branches = [PromptTemplateTuner(catalog=["no"]), PromptTemplateTuner(catalog=["yes"])]
    pipe = BranchingOptimizationPipeline(branches)
    res = pipe.run(module=module, dataset=dataset, objective=_objective(), budget=Budget(max_trials=2))
    assert res.best_fitness == 1.0
    assert "yes" in (res.optimized_module.signature.instructions or "").lower()
