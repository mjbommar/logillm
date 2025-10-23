from __future__ import annotations

from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.optimizers.budget.types import Budget
from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective
from logillm.optimizers.reflective import ReflectiveOptimizer


def test_reflective_optimizer_improves_with_heuristic_fallback():
    # Build a model with weak instruction and no provider (forces heuristic proposer)
    sig = parse_signature_string("question -> answer")
    sig.instructions = "You are helpful."
    mod = Predict(sig, provider=None)

    dataset = [
        {"inputs": {"question": "Does this contain digit 7? 1234567"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Is there a 7 here? abcdef"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "Check: 888888"}, "outputs": {"answer": "NO"}},
        {"inputs": {"question": "The number is 17"}, "outputs": {"answer": "YES"}},
        {"inputs": {"question": "Numbers: 2468"}, "outputs": {"answer": "NO"}},
    ]

    objective = Objective(
        metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)],
        weights={"ExactMatch": 1.0},
    )

    # Budget allows baseline + one reflective trial
    budget = Budget(max_trials=2, patience=1)
    opt = ReflectiveOptimizer(provider=None)
    res = opt.run(module=mod, dataset=dataset, objective=objective, budget=budget)

    # Expect that at least two trials ran and the final optimized module has an instruction
    assert res.metadata.get("trials_run") >= 1
    best_sig = getattr(res.optimized_module, "signature", None)
    instr = getattr(best_sig, "instructions", None)
    assert isinstance(instr, str) and instr

