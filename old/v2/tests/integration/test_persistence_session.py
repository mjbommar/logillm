from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logillm.core.modules import Module
from logillm.core.signatures import BaseSignature, FieldSpec
from logillm.core.types import FieldType, Prediction, Usage
from logillm.optimizers.base import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.parameters.parameter_tuner import GridParameterTuner
from logillm.optimizers.persistence import OptimizationSession


class Tiny(Module):
    async def forward(self, **inputs: Any) -> Prediction:
        label = "hot" if self.config.get("temperature", 0.0) > 0.6 else "cold"
        return Prediction(outputs={"label": label}, usage=Usage(), success=True)


def test_persistence_session_save(tmp_path: Path):
    ds = [{"inputs": {}, "outputs": {"label": "hot"}}]
    mod = Tiny(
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
    objective = Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )
    tuner = GridParameterTuner(space={"temperature": [0.1, 0.8]})
    res = tuner.run(module=mod, dataset=ds, objective=objective, budget=Budget(max_trials=2))
    session_file = tmp_path / "opt.json"
    OptimizationSession(path=str(session_file)).save(result=res)
    data = json.loads(session_file.read_text())
    assert data["best_fitness"] == 1.0
    assert data["trials"] and isinstance(data["trials"], list)
