from __future__ import annotations

from typing import Any

from logillm.core.modules import Module
from logillm.core.signatures import BaseSignature, FieldSpec
from logillm.core.types import FieldType, Prediction, Usage
from logillm.optimizers.base import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.parameters.parameter_tuner import (
    GridParameterTuner,
    RandomParameterTuner,
)


class ParamSensitiveModule(Module):
    async def forward(self, **inputs: Any) -> Prediction:
        temp = float(self.config.get("temperature", 0.0)) if isinstance(self.config, dict) else 0.0
        label = "hot" if temp > 0.6 else "cold"
        return Prediction(outputs={"label": label}, usage=Usage(), success=True)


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


def test_param_tuner_grid_and_random_improves():
    dataset = [{"inputs": {}, "outputs": {"label": "hot"}} for _ in range(5)]
    module = ParamSensitiveModule(
        signature=BaseSignature(
            input_fields={},
            output_fields={
                "label": FieldSpec(
                    name="label",
                    field_type=FieldType.OUTPUT,
                    python_type=str,
                    description="",
                    required=True,
                )
            },
        ),
        config={"temperature": 0.1},
    )
    objective = _objective_for("label")

    # Grid enumerates {0.1, 0.7} and should pick 0.7
    grid = GridParameterTuner(space={"temperature": [0.1, 0.7]})
    res_g = grid.run(module=module, dataset=dataset, objective=objective, budget=Budget(max_trials=4))
    assert res_g.best_fitness == 1.0
    assert res_g.optimized_module.config["temperature"] == 0.7

    # Random samples from (0.7, 0.9) so always hot
    rnd = RandomParameterTuner(space={"temperature": (0.7, 0.9)}, seed=123)
    res_r = rnd.run(module=module, dataset=dataset, objective=objective, budget=Budget(max_trials=3))
    assert res_r.best_fitness == 1.0
    assert res_r.optimized_module.config["temperature"] > 0.6
