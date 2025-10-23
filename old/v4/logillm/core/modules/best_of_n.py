"""
LogiLLM v3 Core Modules - BestOfN

A reliability-oriented wrapper that runs an inner module up to N times with
different rollout_ids and selects the best result according to a reward
function and optional threshold.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from pydantic import BaseModel, Field

from ...logging import get_logger
from .base import ConfigurableModule
from .types import ExecutionContext, ModuleCapability, ModuleResult

logger = get_logger(__name__)


class BestOfNConfig(BaseModel):
    """Configuration for BestOfN wrapper."""

    N: int = Field(default=3, ge=1, description="Max attempts")
    threshold: float = Field(
        default=1.0,
        description="Early stop threshold on the reward function (>= threshold)",
    )
    fail_count: int | None = Field(
        default=None, description="Allowed failures before surfacing an exception"
    )


class BestOfN(ConfigurableModule):
    """
    Execute a wrapped module multiple times and return the best result.

    The reward function receives (args_dict, ModuleResult) and must return a
    float. Execution stops early when reward >= threshold.
    """

    ConfigClass = BestOfNConfig

    def __init__(
        self,
        inner: ConfigurableModule,
        reward_fn: Callable[[dict[str, Any], ModuleResult], float],
        config: dict[str, Any] | BestOfNConfig | None = None,
    ) -> None:
        super().__init__(config)
        self.inner = inner
        # Wrap to avoid accidental parameterization of reward function
        self._reward_fn = lambda args, res: reward_fn(args, res)

    def get_capabilities(self) -> list[ModuleCapability]:
        return [ModuleCapability.ERROR_HANDLING]

    async def _execute_implementation(self, **kwargs: Any) -> Any:  # noqa: D401
        """Run inner module up to N times and return best ModuleResult.data.

        kwargs are passed as execution parameters to the inner module via
        ExecutionContext.parameters. Results use the BestOfN metadata for
        traceability.
        """
        cfg = self.get_config()
        N = int(cfg.N)
        remaining_fail = int(cfg.fail_count or cfg.N)

        # Prepare a base context; allow passing in a context via kwargs
        ctx = kwargs.pop("context", None)
        if not isinstance(ctx, ExecutionContext):
            ctx = ExecutionContext(session_id=f"bestofn_{int(time.time())}")

        # snapshot user params for reward function
        args_dict = dict(kwargs)

        best_reward = float("-inf")
        best_result: ModuleResult | None = None
        base_rollout = int(ctx.parameters.get("rollout_id", 0))

        for i in range(N):
            # Configure a distinct rollout id and normalized LM params
            rid = base_rollout + i
            ctx.parameters["rollout_id"] = rid
            try:
                result = await self.inner.execute_with_context(ctx, **kwargs)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "BestOfN attempt failed",
                    attempt=i + 1,
                    rollout_id=rid,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                remaining_fail -= 1
                if remaining_fail < 0:
                    raise
                continue

            # Compute reward defensively; treat malformed results as failures
            try:
                reward = float(self._reward_fn(args_dict, result))
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "BestOfN reward computation failed; counting as failure",
                    attempt=i + 1,
                    rollout_id=rid,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                remaining_fail -= 1
                if remaining_fail < 0:
                    raise
                continue
            if reward > best_reward:
                best_reward = reward
                best_result = result

            if reward >= float(cfg.threshold):
                break

        # If we never got a result, surface a failed ModuleResult
        if best_result is None:
            return ModuleResult(
                success=False,
                data=None,
                error="No successful attempts",
                metadata={"module": "BestOfN", "attempts": N},
            )

        # Return best_result.data to align with BaseModule contract
        return best_result.data


__all__ = ["BestOfN", "BestOfNConfig"]
