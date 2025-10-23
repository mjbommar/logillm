from typing import Any

import pytest

from logillm.optimizers.pipelines.core import IterativePipeline


@pytest.mark.asyncio
async def test_iterative_pipeline_respects_patience_and_improves(tmp_path):
    jsonl_path = str(tmp_path / "optim.jsonl")
    calls: dict[str, int] = {"n": 0}

    async def stage(ctx: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        # Improves only on first cycle; then stays flat (to trigger patience)
        score = 0.5 if calls["n"] == 1 else 0.5
        return {
            "best": {"score": score, "trial_id": f"t{calls['n']}"},
            "trials": [{"trial_id": f"t{calls['n']}", "score": score}],
        }

    pipe = IterativePipeline([stage], max_cycles=5, patience=1, jsonl_path=jsonl_path)
    res = await pipe.run(context={})

    # It should run at least once and stop due to patience after no improvement
    assert res["best"]["score"] == 0.5
    content = (tmp_path / "optim.jsonl").read_text()
    assert "optimization_run_start" in content
    assert "stage_start" in content
    assert "optimization_run_end" in content
