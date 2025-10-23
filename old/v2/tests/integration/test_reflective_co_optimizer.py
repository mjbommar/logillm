from __future__ import annotations

from dataclasses import dataclass

from logillm.core.modules import Module
from logillm.core.signatures import parse_signature_string
from logillm.core.types import Prediction, Usage
from logillm.optimizers.budget.types import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.reflective import ReflectiveCoOptimizer


@dataclass
class _YesNoDummy(Module):
    """A tiny module that can learn a rule via config or rely on weak instruction.

    - If config["rule"] == "contains7", returns YES iff '7' in question; else always NO.
    """

    def __init__(self) -> None:
        super().__init__()
        self.signature = parse_signature_string("question -> answer")
        self.config = {}

    async def forward(self, **inputs):  # type: ignore[override]
        q = str(inputs.get("question", ""))
        ans = "NO"
        if self.config.get("rule") == "contains7":
            ans = "YES" if "7" in q else "NO"
        # ignore instructions for this test; the co-optimizer will set the rule via ParameterMutation
        return Prediction(outputs={"answer": ans}, usage=Usage(), success=True)


def test_reflective_co_optimizer_with_pareto_and_param_mutation():
    dataset = [
        {"inputs": {"question": "Has 7? 1234567"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "No 7 here"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "The number is 17"}, "outputs": {"answer": "YES"}},
    ]

    objective = Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )

    mod = _YesNoDummy()
    # Budget allows baseline + one reflective step
    budget = Budget(max_trials=2, patience=1)
    opt = ReflectiveCoOptimizer(provider=None, pareto_metrics=("ExactMatch",), param_keys=("rule",))
    res = opt.run(module=mod, dataset=dataset, objective=objective, budget=budget)
    # Optimized module should have learned rule through ParameterMutation
    assert res.metadata.get("trials_run") >= 1
    assert isinstance(res.optimized_module.config, dict)
    assert res.optimized_module.config.get("rule") == "contains7"
    # Pareto frontier attached
    pf = res.metadata.get("pareto_frontier", [])
    assert isinstance(pf, list)

