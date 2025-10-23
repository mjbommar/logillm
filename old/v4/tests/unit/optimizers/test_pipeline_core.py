from typing import Any

import pytest

from logillm.optimizers.pipelines.core import SequentialPipeline


@pytest.mark.asyncio
async def test_sequential_pipeline_runs_and_emits_events(tmp_path):
    jsonl_path = str(tmp_path / "optim.jsonl")

    async def stage1(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["counter"] = ctx.get("counter", 0) + 1
        return {
            "best": {"score": 0.6, "trial_id": "s1"},
            "trials": [{"trial_id": "s1", "score": 0.6}],
        }

    async def stage2(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["counter"] = ctx.get("counter", 0) + 1
        # Outperforms stage1
        return {
            "best": {"score": 0.8, "trial_id": "s2"},
            "trials": [{"trial_id": "s2", "score": 0.8}],
        }

    pipe = SequentialPipeline([stage1, stage2], jsonl_path=jsonl_path)
    res = await pipe.run(context={"metric": "accuracy"})

    assert res["best"]["trial_id"] == "s2"
    assert res["context"]["counter"] == 2

    content = (tmp_path / "optim.jsonl").read_text()
    assert "optimization_run_start" in content
    assert "stage_start" in content
    assert "optimization_run_end" in content
