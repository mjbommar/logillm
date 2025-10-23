from __future__ import annotations

from typing import Any

from logillm.core.modules import Module
from logillm.core.signatures import BaseSignature, FieldSpec
from logillm.core.types import FieldType, Prediction, Usage
from logillm.optimizers.base import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.parameters.parameter_tuner import RandomParameterTuner
from logillm.optimizers.prompt.prompt_template_tuner import PromptTemplateTuner
from logillm.optimizers.pipelines import SequentialOptimizationPipeline


class InstructionSensitiveModule(Module):
    async def forward(self, **inputs: Any) -> Prediction:
        instr = ""
        sig = getattr(self, "signature", None)
        if sig is not None and getattr(sig, "instructions", None):
            instr = sig.instructions or ""
        answer = "yes" if "yes" in instr.lower() else "no"
        return Prediction(outputs={"answer": answer}, usage=Usage(), success=True)


def _objective_for(field: str) -> Objective:
    return Objective(
        metrics=[
            MetricSpec(
                name="ExactMatch",
                direction=MetricDirection.MAXIMIZE,
                scorer=ExactMatch(),
                aggregator=mean,
            )
        ],
        weights={"ExactMatch": 1.0},
    )


def test_template_tuner_and_pipeline():
    dataset = [{"inputs": {}, "outputs": {"answer": "yes"}} for _ in range(3)]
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
            instructions="say something",
        ),
        config={},
    )
    objective = _objective_for("answer")
    budget = Budget(max_trials=5, patience=2)

    # Template tuner should choose instruction containing 'yes'
    tpl = PromptTemplateTuner(catalog=["reply no", "Please answer YES now"])  # order forces improvement
    res_t = tpl.run(module=module, dataset=dataset, objective=objective, budget=budget)
    assert res_t.best_fitness == 1.0
    assert "yes" in (res_t.optimized_module.signature.instructions or "").lower()

    # Pipeline: template then params (no-op params here, but checks wiring)
    pipe = SequentialOptimizationPipeline(
        [
            PromptTemplateTuner(catalog=["no", "yes"]),
            RandomParameterTuner(space={"temperature": (0.1, 0.2)}, seed=1),
        ]
    )
    res_p = pipe.run(module=module, dataset=dataset, objective=objective, budget=budget)
    assert res_p.best_fitness == 1.0
    assert "yes" in (res_p.optimized_module.signature.instructions or "").lower()
