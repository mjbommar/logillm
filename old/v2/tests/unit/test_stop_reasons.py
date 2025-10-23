from __future__ import annotations

from typing import Any

from logillm.optimizers.base import Budget, Optimizer, Trial, TrialResult


class _ConstOpt(Optimizer):
    def __init__(self, score: float = 0.0) -> None:
        super().__init__()
        self.score = score

    def suggest(self, n: int = 1) -> list[Trial]:
        # No suggestions; triggers no_suggestions stop
        return []

    def evaluate(self, trial: Trial) -> TrialResult:
        return TrialResult(
            trial=trial,
            fitness=self.score,
            metrics={"score": self.score},
            constraints={},
        )


def test_runtime_sets_stop_reason_no_suggestions():
    opt = _ConstOpt()
    opt.prepare(module=object(), dataset=[], objective=object(), budget=Budget(max_trials=1))
    res = opt.run()
    assert res.metadata.get("stop_reason") == "no_suggestions"
    snap = res.metadata.get("budget_snapshot", {})
    assert set(["trials", "cost", "tokens", "calls", "best_fitness", "no_improve", "elapsed"]).issubset(set(snap.keys()))
