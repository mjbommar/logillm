from __future__ import annotations

from .pipelines import (
    BranchingOptimizationPipeline as BranchPipeline,
    IterativeOptimizationPipeline as LoopPipeline,
    SequentialOptimizationPipeline as SequentialPipeline,
)

# Backward-compatible shim re-exporting from pipelines
__all__ = ["SequentialPipeline", "LoopPipeline", "BranchPipeline"]
