from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider
from ..evaluate import dataset as _eval_mod
from ..observability import (
    Mutation,
    OptimizationEvent,
    OptimizationEventType,
    OptimizationJSONLWriter,
    TrialCard,
)
from ..propose.hyperparameters import propose_params_grid, propose_params_lhs
from ..search.bayesian import SimpleBayesianSearch


async def search_grid(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    param_grid: Mapping[str, list[Any]],
    base_params: dict[str, Any] | None = None,
    metric: str = "accuracy",
    instructions: str | None = None,
    jsonl_path: str = "logs/optim.jsonl",
) -> dict[str, Any]:
    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"run_grid_{int(time.time() * 1000) % 1_000_000}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_START, run_id=run_id, data={"objective": metric}
        )
    )

    # Baseline
    baseline_id = f"trial_base_{int(time.time() * 1000) % 1_000_000}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_START,
            run_id=run_id,
            trial_id=baseline_id,
            data={"changes": []},
        )
    )
    t0 = time.time()
    score0, details0 = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id=run_id,
        trial_id=baseline_id,
        provider=provider,
        signature=signature,
        dataset=dataset,
        adapter_format=adapter_format,
        metric=metric,
        instructions=instructions,
        generation_params=base_params,
    )
    t1 = time.time()
    card0 = TrialCard(
        run_id=run_id,
        stage_id=None,
        trial_id=baseline_id,
        parent_trial_id=None,
        applied_changes=[],
        metrics=details0.get("metrics", {}),
        fitness=score0,
        usage=details0.get("usage", {}),
        latency_ms_avg=details0.get("latency_ms_avg"),
        errors=details0.get("errors", {}),
        provider=details0.get("provider", {}),
        adapter=adapter_format.value,
        notes="Baseline hyperparameters",
        generation_params=details0.get("generation_params", {}),
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_RESULT,
            run_id=run_id,
            trial_id=baseline_id,
            data={"trial_card": asdict(card0), "duration_ms": (t1 - t0) * 1000.0},
        )
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_END,
            run_id=run_id,
            trial_id=baseline_id,
            data={"status": "completed"},
        )
    )

    best = {"score": score0, "params": dict(base_params or {}), "trial_id": baseline_id}
    trials: list[dict[str, Any]] = [
        {
            "trial_id": baseline_id,
            "score": score0,
            "details": details0,
            "params": dict(base_params or {}),
        }
    ]

    # Proposals
    prop = propose_params_grid(target=signature.__name__, grid=param_grid, base=base_params)
    for m in prop.mutations:
        trial_id = f"trial_grid_{int(time.time() * 1000) % 1_000_000}"
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={"changes": [m.__dict__]},
            )
        )
        t2 = time.time()
        score, details = await _eval_mod.evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=provider,
            signature=signature,
            dataset=dataset,
            adapter_format=adapter_format,
            metric=metric,
            instructions=instructions,
            generation_params=m.to_value,
        )
        t3 = time.time()
        card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=trial_id,
            parent_trial_id=baseline_id,
            applied_changes=[m],
            metrics=details.get("metrics", {}),
            fitness=score,
            usage=details.get("usage", {}),
            latency_ms_avg=details.get("latency_ms_avg"),
            errors=details.get("errors", {}),
            provider=details.get("provider", {}),
            adapter=adapter_format.value,
            notes="Grid hyperparameters",
            generation_params=details.get("generation_params", {}),
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=trial_id,
                data={"trial_card": asdict(card), "duration_ms": (t3 - t2) * 1000.0},
            )
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=trial_id,
                data={"status": "completed"},
            )
        )
        trials.append(
            {
                "trial_id": trial_id,
                "score": score,
                "details": details,
                "params": dict(m.to_value or {}),
            }
        )
        if score >= best["score"]:
            best = {"score": score, "params": dict(m.to_value or {}), "trial_id": trial_id}

    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END, run_id=run_id, data={"best": best}
        )
    )
    return {"best": best, "trials": trials, "run_id": run_id}


async def search_lhs(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    space: Mapping[str, Any],
    n_trials: int,
    base_params: dict[str, Any] | None = None,
    metric: str = "accuracy",
    instructions: str | None = None,
    jsonl_path: str = "logs/optim.jsonl",
    seed: int | None = None,
) -> dict[str, Any]:
    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"run_lhs_{int(time.time() * 1000) % 1_000_000}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_START, run_id=run_id, data={"objective": metric}
        )
    )
    prop = propose_params_lhs(
        target=signature.__name__, space=space, n_samples=n_trials, base=base_params, seed=seed
    )

    best = {"score": -1.0, "params": dict(base_params or {}), "trial_id": None}
    trials: list[dict[str, Any]] = []
    baseline_noted = False
    for i, m in enumerate(prop.mutations):
        trial_id = f"trial_lhs_{i + 1}"
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={"changes": [m.__dict__]},
            )
        )
        t0 = time.time()
        score, details = await _eval_mod.evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=provider,
            signature=signature,
            dataset=dataset,
            adapter_format=adapter_format,
            metric=metric,
            instructions=instructions,
            generation_params=m.to_value,
        )
        t1 = time.time()
        card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=trial_id,
            parent_trial_id=None if not baseline_noted else trials[0]["trial_id"],
            applied_changes=[m],
            metrics=details.get("metrics", {}),
            fitness=score,
            usage=details.get("usage", {}),
            latency_ms_avg=details.get("latency_ms_avg"),
            errors=details.get("errors", {}),
            provider=details.get("provider", {}),
            adapter=adapter_format.value,
            notes="LHS hyperparameters",
            generation_params=details.get("generation_params", {}),
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=trial_id,
                data={"trial_card": asdict(card), "duration_ms": (t1 - t0) * 1000.0},
            )
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=trial_id,
                data={"status": "completed"},
            )
        )
        trials.append(
            {
                "trial_id": trial_id,
                "score": score,
                "details": details,
                "params": dict(m.to_value or {}),
            }
        )
        baseline_noted = True
        if best["trial_id"] is None or score >= best["score"]:
            best = {"score": score, "params": dict(m.to_value or {}), "trial_id": trial_id}

    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END, run_id=run_id, data={"best": best}
        )
    )
    return {"best": best, "trials": trials, "run_id": run_id}


async def search_bayesian(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    space: Mapping[str, Any],
    n_trials: int,
    warmup: int = 5,
    base_params: dict[str, Any] | None = None,
    metric: str = "accuracy",
    instructions: str | None = None,
    jsonl_path: str = "logs/optim.jsonl",
    seed: int | None = None,
    acquisition: str = "ucb",
) -> dict[str, Any]:
    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"run_bayes_{int(time.time() * 1000) % 1_000_000}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_START, run_id=run_id, data={"objective": metric}
        )
    )
    bo = SimpleBayesianSearch(dict(space), n_warmup=warmup, seed=seed, acquisition=acquisition)

    best = {"score": -1.0, "params": dict(base_params or {}), "trial_id": None}
    trials: list[dict[str, Any]] = []

    for i in range(int(n_trials)):
        cfg = bo.suggest(1)[0]
        params = dict(base_params or {})
        params.update(cfg)
        trial_id = f"trial_bayes_{i + 1}"
        m = Mutation(
            change_id=f"chg_bayes_{i + 1}",
            type="hyperparameters",
            target=signature.__name__,
            from_value=base_params,
            to_value=params,
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={"changes": [m.__dict__]},
            )
        )
        t0 = time.time()
        score, details = await _eval_mod.evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=provider,
            signature=signature,
            dataset=dataset,
            adapter_format=adapter_format,
            metric=metric,
            instructions=instructions,
            generation_params=params,
        )
        t1 = time.time()
        bo.update(cfg, score)
        card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=trial_id,
            parent_trial_id=None,
            applied_changes=[m],
            metrics=details.get("metrics", {}),
            fitness=score,
            usage=details.get("usage", {}),
            latency_ms_avg=details.get("latency_ms_avg"),
            errors=details.get("errors", {}),
            provider=details.get("provider", {}),
            adapter=adapter_format.value,
            notes="Bayesian hyperparameters",
            generation_params=details.get("generation_params", {}),
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=trial_id,
                data={"trial_card": asdict(card), "duration_ms": (t1 - t0) * 1000.0},
            )
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=trial_id,
                data={"status": "completed"},
            )
        )
        trials.append(
            {"trial_id": trial_id, "score": score, "details": details, "params": dict(params)}
        )
        if best["trial_id"] is None or score >= best["score"]:
            best = {"score": score, "params": dict(params), "trial_id": trial_id}

    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END, run_id=run_id, data={"best": best}
        )
    )
    return {"best": best, "trials": trials, "run_id": run_id}


__all__ = ["search_grid", "search_lhs", "search_bayesian"]
