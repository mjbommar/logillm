from __future__ import annotations

from typing import Any

from logillm.core.modules import Module
from logillm.core.signatures import BaseSignature, FieldSpec
from logillm.core.types import FieldType, Prediction, Usage
from logillm.optimizers.base import Budget
from logillm.optimizers.demos.bootstrapped_demo_selector import BootstrappedDemoSelector
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective


class DemoAwareModule(Module):
    async def forward(self, **inputs: Any) -> Prediction:
        # If demos exist and any demo output is 'yes', then answer 'yes'
        meta = getattr(self, "metadata", {}) or {}
        demos = meta.get("demos_selected", [])
        if any((d.get("outputs", {}).get("answer") == "yes") for d in demos):
            return Prediction(outputs={"answer": "yes"}, usage=Usage(), success=True)
        # Otherwise say 'no'
        return Prediction(outputs={"answer": "no"}, usage=Usage(), success=True)


def _objective_for(field: str) -> Objective:
    return Objective(
        metrics=[MetricSpec(name="ExactMatch", direction=MetricDirection.MAXIMIZE, scorer=ExactMatch(), aggregator=mean)],
        weights={"ExactMatch": 1.0},
    )


def test_bootstrap_demo_curator_creates_and_uses_demos():
    dataset = [
        {"inputs": {}, "outputs": {"answer": "yes"}},
        {"inputs": {}, "outputs": {"answer": "yes"}},
    ]
    module = DemoAwareModule(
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
        ),
        config={},
    )
    objective = _objective_for("answer")

    boot = BootstrappedDemoSelector(k=1)
    res = boot.run(module=module, dataset=dataset, objective=objective, budget=Budget(max_trials=2))
    # The curated demos should appear in metadata
    assert res.optimized_module.metadata.get("demos_selected")
    # After bootstrapping, DemoAwareModule returns 'yes' due to demos
    assert res.best_fitness == 1.0
