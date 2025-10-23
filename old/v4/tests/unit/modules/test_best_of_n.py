import asyncio
from typing import Any

import pytest

from logillm.core.modules.base import ConfigurableModule
from logillm.core.modules.best_of_n import BestOfN, BestOfNConfig
from logillm.core.modules.types import ExecutionContext, ModuleCapability


class FakeInner(ConfigurableModule):
    def get_capabilities(self):  # noqa: D401
        return [ModuleCapability.IMPROVEMENT]

    async def _execute_implementation(self, **kwargs: Any) -> Any:
        # Use rollout_id from context to simulate stochasticity
        rid = int(self.context.get("rollout_id", 0))
        # Return data for reward function
        return {"val": rid}


@pytest.mark.unit
def test_best_of_n_basic():
    inner = FakeInner()

    def reward(args: dict[str, Any], res):
        return float(res.data.get("val", 0.0))

    bon = BestOfN(inner=inner, reward_fn=reward, config=BestOfNConfig(N=3, threshold=2.0))
    ctx = ExecutionContext(session_id="t1", parameters={"rollout_id": 0})
    result = asyncio.run(bon.execute_with_context(ctx))

    assert result.success is True
    # Early stop at rollout_id >= 2
    assert isinstance(result.data, dict)
    assert result.data.get("val") in (2, 3)


@pytest.mark.unit
def test_best_of_n_failures_allowed():
    class Flaky(FakeInner):
        async def _execute_implementation(self, **kwargs: Any) -> Any:  # noqa: D401
            rid = int(self.context.get("rollout_id", 0))
            if rid < 2:
                raise RuntimeError("transient")
            return {"val": rid}

    inner = Flaky()

    def reward(args: dict[str, Any], res):
        return float(res.data.get("val", 0.0))

    bon = BestOfN(
        inner=inner, reward_fn=reward, config=BestOfNConfig(N=3, threshold=2.0, fail_count=2)
    )
    ctx = ExecutionContext(session_id="t2", parameters={"rollout_id": 0})
    result = asyncio.run(bon.execute_with_context(ctx))
    assert result.success is True
    assert result.data.get("val") in (2, 3)
