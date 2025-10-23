from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider
from ..evaluate import dataset as _eval_mod
from ..observability import (
    OptimizationEvent,
    OptimizationEventType,
    OptimizationJSONLWriter,
    TrialCard,
)
from ..propose.demos import select_diverse_demos, select_top_k_demos
from ..propose.examples import (
    bootstrap_examples,
    bootstrap_examples_learned,
    propose_examples_contrastive,
)
from ..propose.knn_fewshot import select_knn_representatives
from .base import Objective, OptimizeResult, Trial, to_examples_artifacts


class ExampleOptimizer:
    """Choose K few-shots for a signature with an intuitive API.

    - strategy:
      - "select": pick K from a labeled pool using either 'topk' (by pool score) or 'knn'
      - "bootstrap": synthesize extras from dev set, then select
      - "rewrite": bootstrap + add contrastive near-miss examples, then select
    """

    def __init__(
        self,
        provider: BaseProvider,
        signature: type[Signature],
        *,
        adapter_format: AdapterFormat = AdapterFormat.JSON,
        objective: Objective | None = None,
        jsonl_path: str = "logs/optim.jsonl",
    ) -> None:
        self.provider = provider
        self.signature = signature
        self.adapter_format = adapter_format
        self.objective = objective or Objective(metric="accuracy", alpha_cost=0.0)
        self.writer = OptimizationJSONLWriter(jsonl_path)

    async def optimize(
        self,
        *,
        train_pool: Sequence[dict[str, Any]] | None,
        dev_set: Sequence[dict[str, Any]],
        K: int = 4,
        strategy: Literal["select", "bootstrap", "rewrite"] = "select",
        proposal_strategy: Literal["topk", "knn", "diverse"] = "topk",
        use_learn: bool = True,
        metric: str = "accuracy",
        instructions: str | None = None,
    ) -> OptimizeResult:
        run_id = f"run_examples_{int(time.time() * 1000) % 1_000_000}"
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=run_id,
                data={"objective": metric},
            )
        )

        trials: list[Trial] = []

        # Baseline: no demos
        base_id = f"trial_base_{int(time.time() * 1000) % 1_000_000}"
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=base_id,
                data={"proposed_by": "baseline", "changes": []},
            )
        )
        t0 = time.time()
        base_score, base_details = await _eval_mod.evaluate_dataset(
            writer=self.writer,
            run_id=run_id,
            trial_id=base_id,
            provider=self.provider,
            signature=self.signature,
            dataset=dev_set,
            adapter_format=self.adapter_format,
            metric=metric,
            instructions=instructions,
        )
        t1 = time.time()
        base_card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=base_id,
            parent_trial_id=None,
            applied_changes=[],
            metrics=base_details.get("metrics", {}),
            fitness=base_score,
            usage=base_details.get("usage", {}),
            latency_ms_avg=base_details.get("latency_ms_avg"),
            errors=base_details.get("errors", {}),
            provider=base_details.get("provider", {}),
            adapter=self.adapter_format.value,
            notes="Baseline without demonstrations",
            generation_params=base_details.get("generation_params", {}),
        )
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=base_id,
                data={"trial_card": asdict(base_card), "duration_ms": (t1 - t0) * 1000.0},
            )
        )
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=base_id,
                data={"status": "completed"},
            )
        )
        trials.append(
            Trial(
                trial_id=base_id,
                score=self.objective.evaluate(base_details),
                metrics=base_details.get("metrics", {}),
                usage=base_details.get("usage", {}),
                details=base_details,
                config={"examples": []},
            )
        )

        # Prepare candidate examples according to strategy
        pool = list(train_pool or [])
        selected_examples: list[dict[str, Any]] = []
        if strategy in ("bootstrap", "rewrite"):
            cats_sorted = sorted(
                {d.get("category") for d in dev_set if d.get("category")}
                | {d.get("category") for d in pool if d.get("category")}
            )
            prop = (bootstrap_examples_learned if use_learn else bootstrap_examples)(
                list(dev_set), categories=cats_sorted, max_new=max(0, K * 2), balance=True
            )
            boot = prop.artifacts.get("examples", [])
            pool = pool + [
                {
                    "text": ex.get("input", {}).get("text"),
                    "category": ex.get("output", {}).get("category"),
                    "score": 0.0,
                }
                for ex in to_examples_artifacts(boot)
            ]
            if strategy == "rewrite":
                con = propose_examples_contrastive(
                    list(dev_set), categories=cats_sorted, per_category=1
                )
                cex = con.artifacts.get("examples", [])
                pool = pool + [
                    {"text": e.get("text"), "category": e.get("category"), "score": 0.0}
                    for e in cex
                ]

        if proposal_strategy == "topk":
            # Expect pool items to have optional 'score'; fall back to presence ordering
            prop2 = select_top_k_demos(pool, k=K, target=self.signature.__name__)
            selected_examples = prop2.artifacts.get("examples", [])
        elif proposal_strategy == "knn":
            # KNN representatives from dev_set
            prop2 = select_knn_representatives(
                list(dev_set),
                k_per_category=max(
                    1, K // max(1, len({d.get("category") for d in dev_set if d.get("category")}))
                ),
                target=self.signature.__name__,
            )
            selected_examples = prop2.artifacts.get("examples", [])
        else:
            # Diverse per-category rotation from pool
            prop2 = select_diverse_demos(pool, k=K, target=self.signature.__name__)
            selected_examples = prop2.artifacts.get("examples", [])

        # Evaluate candidate with selected demos
        cand_id = f"trial_demos_{len(selected_examples)}"
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=cand_id,
                data={"proposed_by": "examples", "changes": []},
            )
        )
        t2 = time.time()
        cand_score, cand_details = await _eval_mod.evaluate_dataset(
            writer=self.writer,
            run_id=run_id,
            trial_id=cand_id,
            provider=self.provider,
            signature=self.signature,
            dataset=dev_set,
            adapter_format=self.adapter_format,
            metric=metric,
            instructions=instructions,
            examples=selected_examples,
        )
        t3 = time.time()
        cand_card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=cand_id,
            parent_trial_id=base_id,
            applied_changes=[],
            metrics=cand_details.get("metrics", {}),
            fitness=cand_score,
            usage=cand_details.get("usage", {}),
            latency_ms_avg=cand_details.get("latency_ms_avg"),
            errors=cand_details.get("errors", {}),
            provider=cand_details.get("provider", {}),
            adapter=self.adapter_format.value,
            notes=f"Evaluate with {len(selected_examples)} demonstrations",
            generation_params=cand_details.get("generation_params", {}),
        )
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=cand_id,
                data={"trial_card": asdict(cand_card), "duration_ms": (t3 - t2) * 1000.0},
            )
        )
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=cand_id,
                data={"status": "completed"},
            )
        )

        trials.append(
            Trial(
                trial_id=cand_id,
                score=self.objective.evaluate(cand_details),
                metrics=cand_details.get("metrics", {}),
                usage=cand_details.get("usage", {}),
                details=cand_details,
                config={"examples": selected_examples},
            )
        )

        # Choose best by objective
        best_trial = max(trials, key=lambda t: t.score)
        return OptimizeResult(
            best_score=best_trial.score,
            best_config=dict(best_trial.config),
            trials=trials,
            run_id=run_id,
        )


__all__ = ["ExampleOptimizer"]
