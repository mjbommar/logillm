from typing import Any

import pytest

from logillm.optimizers.pipelines.core import BranchingPipeline


@pytest.mark.asyncio
async def test_branching_pipeline_picks_best_branch(tmp_path):
    jsonl_path = str(tmp_path / "optim.jsonl")

    async def branch1_stage(ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "best": {"score": 0.6, "trial_id": "b1"},
            "trials": [{"trial_id": "b1", "score": 0.6}],
        }

    async def branch2_stage(ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "best": {"score": 0.9, "trial_id": "b2"},
            "trials": [{"trial_id": "b2", "score": 0.9}],
        }

    pipe = BranchingPipeline([[branch1_stage], [branch2_stage]], jsonl_path=jsonl_path)
    res = await pipe.run(context={})

    assert res["best"]["trial_id"] == "b2"
    assert res["best_branch_index"] == 2

    content = (tmp_path / "optim.jsonl").read_text()
    assert "optimization_run_start" in content
    assert "stage_start" in content
    assert "optimization_run_end" in content
