from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ..observability import OptimizationEvent, OptimizationEventType, OptimizationJSONLWriter
from ..simple import (
    AdapterOptimizer,
    ExampleOptimizer,
    HyperparameterOptimizer,
    InstructionOptimizer,
    ModelOptimizer,
    Objective,
)


@dataclass
class CoOptimizeConfig:
    """Config for multi-step co-optimization.

    Steps toggle which single-knob optimizers to run in sequence.
    Beam size is reserved for future multi-candidate support (>=1).
    """

    adapter_format: AdapterFormat = AdapterFormat.JSON
    objective: Objective = field(
        default_factory=lambda: Objective(metric="accuracy", alpha_cost=0.0)
    )
    # Steps
    use_examples: bool = True
    use_instructions: bool = True
    use_hyperparams: bool = True
    use_adapter: bool = False
    use_model: bool = False
    instruction_families: Sequence[str] = ("clarify", "reasoning")
    # Search settings
    beam_size: int = 1  # number of candidate configs to keep between steps (global beam)
    per_candidate_expansions: int = (
        3  # how many trial children to take from each step (when available)
    )
    rounds: int = 1  # how many end-to-end passes to run (>=1)
    early_stopping_patience: int = 0  # stop if no improvement for N consecutive rounds (0 disables)
    early_stopping_min_delta: float = 0.0  # minimum improvement to reset patience
    examples_strategies: Sequence[str] = ("select:topk", "select:knn")
    hparam_method: str = "grid"
    # Logging
    jsonl_path: str = "logs/optim.jsonl"


class CoOptimizer:
    """Compose single-knob optimizers into a simple, reliable workflow.

    Current strategy is sequential (beam size 1):
      [examples] -> [instructions] -> [hyperparams] -> [adapter] -> [model]
    Returns an aggregated result with the best config found at each step.
    """

    def __init__(
        self,
        provider: Any,
        signature: type[Signature],
        config: CoOptimizeConfig | None = None,
    ) -> None:
        self.provider = provider
        self.signature = signature
        self.cfg = config or CoOptimizeConfig()
        self.writer = OptimizationJSONLWriter(self.cfg.jsonl_path)

    async def optimize(
        self,
        *,
        dataset: Iterable[dict[str, Any]],
        instructions: str,
        categories: Sequence[str] | None = None,
        train_pool: Sequence[dict[str, Any]] | None = None,
        hparam_grid: Mapping[str, Sequence[Any]] | None = None,
        model_candidates: Sequence[Mapping[str, str]] | None = None,
        build_provider: Callable[[Mapping[str, str]], Any] | None = None,
    ) -> dict[str, Any]:
        # Emit a high-level RUN_START for the co-optimization session
        run_id = f"run_co_{__name__}_{int(time.time() * 1000) % 1_000_000}"
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=run_id,
                data={"objective": self.cfg.objective.metric, "beam_size": self.cfg.beam_size},
            )
        )

        @dataclass
        class Candidate:
            instructions: str
            examples: list[dict[str, Any]]
            params: dict[str, Any]
            adapter: str
            model: Mapping[str, str] | None
            score: float

        # Initialize beam with a single baseline candidate
        beam: list[Candidate] = [
            Candidate(
                instructions=instructions,
                examples=[],
                params={"max_tokens": 256},
                adapter=self.cfg.adapter_format.value,
                model={
                    "provider": getattr(self.provider, "provider_type", None).value
                    if getattr(self.provider, "provider_type", None)
                    else None,
                    "model": getattr(self.provider, "model", None),
                },
                score=0.0,
            )
        ]

        scores: dict[str, float] = {}

        # Helper to keep top-k globally by score
        def _top_k(cands: list[Candidate], k: int) -> list[Candidate]:
            return sorted(cands, key=lambda c: c.score, reverse=True)[: max(1, k)]

        best_overall = float("-inf")
        no_improve = 0
        round_summaries = []
        stopped_early = None
        total_rounds = max(1, int(self.cfg.rounds))
        for _round in range(total_rounds):
            # 1) Examples
            if self.cfg.use_examples:
                next_beam: list[Candidate] = []
                for cand in beam:
                    ex = ExampleOptimizer(
                        self.provider,
                        self.signature,
                        adapter_format=self.cfg.adapter_format,
                        objective=self.cfg.objective,
                        jsonl_path=self.cfg.jsonl_path,
                    )
                    families = list(self.cfg.examples_strategies or ("select:topk",))
                    for fam in families:
                        strat, _, ps = fam.partition(":")
                        strategy = strat or "select"
                        proposal_strategy = ps or (
                            "knn" if strategy == "select" and fam.endswith(":knn") else "topk"
                        )
                        use_learn = True if strategy == "bootstrap" else False
                        ex = ExampleOptimizer(
                            self.provider,
                            self.signature,
                            adapter_format=self.cfg.adapter_format,
                            objective=self.cfg.objective,
                            jsonl_path=self.cfg.jsonl_path,
                        )
                        r = await ex.optimize(
                            train_pool=train_pool or [],
                            dev_set=list(dataset),
                            K=4,
                            strategy=strategy
                            if strategy in ("select", "bootstrap", "rewrite")
                            else "select",
                            proposal_strategy=proposal_strategy
                            if proposal_strategy in ("topk", "knn", "diverse")
                            else "topk",
                            use_learn=use_learn,
                            instructions=cand.instructions,
                        )
                        next_beam.append(
                            Candidate(
                                instructions=cand.instructions,
                                examples=list(r.best_config.get("examples", [])),
                                params=dict(cand.params),
                                adapter=cand.adapter,
                                model=cand.model,
                                score=float(r.best_score),
                            )
                        )
                beam = _top_k(next_beam or beam, self.cfg.beam_size)
                scores["examples"] = max((c.score for c in beam), default=0.0)

                ins = InstructionOptimizer(
                    self.provider,
                    self.signature,
                    categories=list(categories or []),
                    adapter_format=self.cfg.adapter_format,
                    objective=self.cfg.objective,
                    jsonl_path=self.cfg.jsonl_path,
                    families=list(self.cfg.instruction_families or ("clarify",)),
                )
            if self.cfg.use_instructions:
                next_beam = []
                for cand in beam:
                    ins = InstructionOptimizer(
                        self.provider,
                        self.signature,
                        categories=list(categories or []),
                        adapter_format=self.cfg.adapter_format,
                        objective=self.cfg.objective,
                        jsonl_path=self.cfg.jsonl_path,
                    )
                    r = await ins.optimize(list(dataset), initial_instructions=cand.instructions)
                    trials = getattr(r, "trials", [])
                    if trials:
                        for t in trials[: self.cfg.per_candidate_expansions]:
                            next_beam.append(
                                Candidate(
                                    instructions=str(
                                        t.config.get("instructions", cand.instructions)
                                    ),
                                    examples=list(cand.examples),
                                    params=dict(cand.params),
                                    adapter=cand.adapter,
                                    model=cand.model,
                                    score=float(t.score),
                                )
                            )
                    else:
                        next_beam.append(
                            Candidate(
                                instructions=str(
                                    r.best_config.get("instructions", cand.instructions)
                                ),
                                examples=list(cand.examples),
                                params=dict(cand.params),
                                adapter=cand.adapter,
                                model=cand.model,
                                score=float(r.best_score),
                            )
                        )
                beam = _top_k(next_beam or beam, self.cfg.beam_size)
                scores["instructions"] = max((c.score for c in beam), default=0.0)

            # 3) Hyperparameters
            if self.cfg.use_hyperparams:
                next_beam = []
                hp = HyperparameterOptimizer(
                    self.provider,
                    self.signature,
                    adapter_format=self.cfg.adapter_format,
                    objective=self.cfg.objective,
                    jsonl_path=self.cfg.jsonl_path,
                )
                grid = hparam_grid or {"temperature": [0.0, 0.3]}
                for cand in beam:
                    r = await hp.optimize_grid(
                        list(dataset),
                        param_grid=grid,
                        base_params=cand.params or {"max_tokens": 256},
                        instructions=cand.instructions,
                    )
                    trials = getattr(r, "trials", [])
                    if trials:
                        for t in trials[: self.cfg.per_candidate_expansions]:
                            next_beam.append(
                                Candidate(
                                    instructions=cand.instructions,
                                    examples=list(cand.examples),
                                    params=dict(t.config.get("generation_params", cand.params)),
                                    adapter=cand.adapter,
                                    model=cand.model,
                                    score=float(t.score),
                                )
                            )
                    else:
                        next_beam.append(
                            Candidate(
                                instructions=cand.instructions,
                                examples=list(cand.examples),
                                params=dict(r.best_config.get("generation_params", cand.params)),
                                adapter=cand.adapter,
                                model=cand.model,
                                score=float(r.best_score),
                            )
                        )
                beam = _top_k(next_beam or beam, self.cfg.beam_size)
                scores["hyperparams"] = max((c.score for c in beam), default=0.0)

            # 4) Adapter
            if self.cfg.use_adapter:
                next_beam = []
                for cand in beam:
                    ad = AdapterOptimizer(
                        self.provider,
                        self.signature,
                        objective=self.cfg.objective,
                        jsonl_path=self.cfg.jsonl_path,
                    )
                    r = await ad.optimize(
                        list(dataset),
                        base_adapter=AdapterFormat(cand.adapter),
                        other_adapters=[AdapterFormat.CHAT]
                        if cand.adapter != AdapterFormat.CHAT.value
                        else [AdapterFormat.JSON],
                        instructions=cand.instructions,
                    )
                    trials = getattr(r, "trials", [])
                    if trials:
                        for t in trials[: self.cfg.per_candidate_expansions]:
                            next_beam.append(
                                Candidate(
                                    instructions=cand.instructions,
                                    examples=list(cand.examples),
                                    params=dict(cand.params),
                                    adapter=str(t.config.get("adapter", cand.adapter)),
                                    model=cand.model,
                                    score=float(t.score),
                                )
                            )
                    else:
                        next_beam.append(
                            Candidate(
                                instructions=cand.instructions,
                                examples=list(cand.examples),
                                params=dict(cand.params),
                                adapter=str(r.best_config.get("adapter", cand.adapter)),
                                model=cand.model,
                                score=float(r.best_score),
                            )
                        )
                beam = _top_k(next_beam or beam, self.cfg.beam_size)
                scores["adapter"] = max((c.score for c in beam), default=0.0)

            # 5) Model
            if self.cfg.use_model and model_candidates:
                next_beam = []
                for cand in beam:
                    mo = ModelOptimizer(
                        self.provider,
                        self.signature,
                        adapter_format=self.cfg.adapter_format,
                        objective=self.cfg.objective,
                        jsonl_path=self.cfg.jsonl_path,
                    )
                    r = await mo.optimize(
                        list(dataset),
                        instructions=cand.instructions,
                        candidates=list(model_candidates),
                        build_provider=build_provider,
                    )
                    trials = getattr(r, "trials", [])
                    if trials:
                        for t in trials[: self.cfg.per_candidate_expansions]:
                            next_beam.append(
                                Candidate(
                                    instructions=cand.instructions,
                                    examples=list(cand.examples),
                                    params=dict(cand.params),
                                    adapter=cand.adapter,
                                    model={
                                        "provider": t.config.get("provider"),
                                        "model": t.config.get("model"),
                                    },
                                    score=float(t.score),
                                )
                            )
                    else:
                        next_beam.append(
                            Candidate(
                                instructions=cand.instructions,
                                examples=list(cand.examples),
                                params=dict(cand.params),
                                adapter=cand.adapter,
                                model={
                                    "provider": r.best_config.get("provider"),
                                    "model": r.best_config.get("model"),
                                },
                                score=float(r.best_score),
                            )
                        )

                beam = _top_k(next_beam or beam, self.cfg.beam_size)
                scores["model"] = max((c.score for c in beam), default=0.0)

            # Round summary and early stopping check
            def _hash_text(text: str) -> str:
                try:
                    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()
                except Exception:
                    return ""

            beam_top = _top_k(list(beam), self.cfg.beam_size)
            summary = {
                "round": _round + 1,
                "top_k": [
                    {
                        "score": float(c.score),
                        "examples_count": len(c.examples or []),
                        "params": {
                            k: v
                            for k, v in (c.params or {}).items()
                            if k in ("temperature", "top_p", "max_tokens")
                        },
                        "instructions_hash": _hash_text(c.instructions),
                    }
                    for c in beam_top
                ],
                "scores": dict(scores),
            }
            round_summaries.append(summary)
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_PROGRESS,
                    run_id=run_id,
                    stage_id=f"round_{_round + 1}",
                    data={"beam_top_k": summary["top_k"], "scores": summary["scores"]},
                )
            )

            # Early stopping after each full round
            best_round = max((c.score for c in beam), default=0.0)
            if best_round > best_overall + float(self.cfg.early_stopping_min_delta):
                best_overall = best_round
                no_improve = 0
            else:
                no_improve += 1
                if int(self.cfg.early_stopping_patience) > 0 and no_improve >= int(
                    self.cfg.early_stopping_patience
                ):
                    stopped_early = {
                        "reason": "no_improvement",
                        "round_at": _round + 1,
                        "patience": int(self.cfg.early_stopping_patience),
                        "min_delta": float(self.cfg.early_stopping_min_delta),
                    }
                    break

        # Best final candidate
        best = _top_k(beam, 1)[0]
        result = {
            "scores": scores,
            "instructions": best.instructions,
            "examples": best.examples,
            "generation_params": best.params,
            "adapter": best.adapter,
            "model": best.model,
        }

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_END,
                run_id=run_id,
                data={
                    "result_keys": sorted(result.keys()),
                    "final_score": best.score,
                    "early_stop": stopped_early,
                    "round_summaries": round_summaries,
                },
            )
        )
        return result


__all__ = ["CoOptimizeConfig", "CoOptimizer"]
