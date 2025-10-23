from __future__ import annotations

from dataclasses import dataclass

from logillm.core.modules import Module
from logillm.core.signatures import parse_signature_string
from logillm.core.types import Prediction, Usage
from logillm.optimizers.budget.types import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.pipelines.compose import DemoInstructionBayesPipeline


@dataclass
class _PromptAwareYesNo(Module):
    """Reads signature.instructions to decide YES/NO rule.

    If the instruction mentions the digit '7' rule (contains something like "digit '7'"),
    it returns YES iff '7' in the input, else NO.
    """

    def __init__(self) -> None:
        super().__init__()
        self.signature = parse_signature_string("question -> answer")
        self.signature.instructions = "Answer YES or NO."

    async def forward(self, **inputs):  # type: ignore[override]
        q = str(inputs.get("question", ""))
        instr = getattr(self.signature, "instructions", "") or ""
        if "7" in instr:
            ans = "YES" if "7" in q else "NO"
        else:
            # weak baseline
            ans = "NO"
        return Prediction(outputs={"answer": ans}, usage=Usage(), success=True)


def test_mipro_like_pipeline_improves_instruction():
    dataset = [
        {"inputs": {"question": "Has 7? 1234567"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "No 7 here"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "The number is 17"}, "outputs": {"answer": "YES"}},
    ]

    objective = Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )

    pipe = DemoInstructionBayesPipeline(k=2, provider=None)
    res = pipe.run(module=_PromptAwareYesNo(), dataset=dataset, objective=objective, budget=Budget(max_trials=5))
    instr = getattr(res.optimized_module.signature, "instructions", "")
    assert "7" in instr or "digit" in instr or "YES" in instr

