from typing import Any

import pytest

from logillm.optimizers.base.orchestrator import BaseOrchestrator
from logillm.optimizers.observability import Mutation


class _DummyOrchestrator(BaseOrchestrator):
    def __init__(self, *, jsonl_path: str) -> None:
        super().__init__(jsonl_path=jsonl_path)
        self._step = 0

    def prepare_context(self, **kwargs: Any) -> dict[str, Any]:
        return {"prepared": True}

    def propose_next(self, *, context: dict[str, Any]) -> list[Mutation]:
        # Propose exactly one mutation, then stop
        if self._step > 0:
            return []
        self._step += 1
        return [
            Mutation(
                change_id="c1",
                type="hyperparameters",
                target="Dummy",
                to_value={"temperature": 0.2},
            )
        ]

    async def evaluate_proposal(
        self, *, context: dict[str, Any], trial_id: str, mutations: list[Mutation]
    ) -> tuple[float, dict[str, Any]]:
        # Deterministic score based on whether we have a mutation
        score = 0.7 if mutations else 0.5
        return score, {
            "metrics": {"accuracy": score},
            "provider": {"provider": "mock", "model": "m"},
        }


@pytest.mark.asyncio
async def test_base_orchestrator_runs_and_records(tmp_path):
    jsonl_path = tmp_path / "optim.jsonl"
    orch = _DummyOrchestrator(jsonl_path=str(jsonl_path))
    res = await orch.run()

    # Structure checks
    assert isinstance(res.get("run_id"), str)
    assert isinstance(res.get("trials"), list)
    assert res["best"]["fitness"] >= 0.5

    # JSONL should contain run and trial events
    content = jsonl_path.read_text()
    assert "optimization_run_start" in content
    assert "trial_start" in content
    assert "optimization_run_end" in content
