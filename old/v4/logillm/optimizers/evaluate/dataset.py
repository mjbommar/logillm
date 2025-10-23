from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...logging import async_logging_context
from ...providers.base import BaseProvider
from ..base.events import stage_span
from ..metrics.fitness import compute_fitness_from_metrics
from ..metrics.judges import LLMJudge
from ..metrics.scorers import compute_metric
from ..metrics.spec import FitnessSpec, MetricSpec
from ..observability import OptimizationEvent, OptimizationEventType, OptimizationJSONLWriter

COMPONENT_ID = __name__ + ":evaluate_dataset"


async def evaluate_dataset(
    *,
    writer: OptimizationJSONLWriter,
    run_id: str,
    trial_id: str,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    metric: str = "accuracy",
    instructions: str | None = None,
    generation_params: dict[str, Any] | None = None,
    judge_rubric: str | None = None,
    judge_provider: BaseProvider | None = None,
    concurrency: int | None = None,
    progress_every: int = 10,
    examples: list[dict[str, Any]] | None = None,
    repeats: int = 1,
    aggregate: dict[str, Any] | None = None,
    use_cache: bool = True,
) -> tuple[float, dict[str, Any]]:
    stage_id = trial_id + "_eval"
    with stage_span(
        writer=writer,
        run_id=run_id,
        stage_type="evaluate.dataset",
        component=evaluate_dataset,
        stage_id=stage_id,
        config_snapshot={"metric": metric, "adapter_format": adapter_format.value},
    ):
        sig = signature()
        if instructions is not None:
            try:
                sig.instructions = instructions  # type: ignore[attr-defined]
            except Exception:
                pass
        # Attach examples to signature if provided
        if examples:
            try:
                sig._examples = list(examples)  # type: ignore[attr-defined]
            except Exception:
                pass
        gold: list[Any] = []
        preds: list[Any] = []
        total_latency = 0.0
        n = 0
        first_mode: dict[str, Any] | None = None
        usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cost": 0.0,
            "completion_cost": 0.0,
            "total_cost": 0.0,
            "reasoning_tokens": 0,
            "reasoning_cost": 0.0,
        }
        errors: dict[str, int] = {}

        # For judge-based metrics, we will evaluate using an LLM judge after obtaining predictions.
        use_judge = metric.lower() in ("judge", "judge_score")

        judge_scores: list[float] = []
        judge_justifications: list[str] = []
        judge_usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cost": 0.0,
            "completion_cost": 0.0,
            "total_cost": 0.0,
            "reasoning_tokens": 0,
            "reasoning_cost": 0.0,
        }
        prov_for_judge = judge_provider or provider
        judge: LLMJudge | None = (
            LLMJudge(prov_for_judge, rubric=judge_rubric) if use_judge else None
        )

        async def _process_item(item: dict[str, Any]) -> tuple[Any, Any]:
            nonlocal total_latency, first_mode
            text = item.get("text") or item.get("ticket") or item.get("message")
            expected = item.get("category")
            if text is None or expected is None:
                return expected, None
            t0l = time.time()
            pred_val: Any | None = None
            try:
                import asyncio
                import random

                retries = int((generation_params or {}).get("_retries", 2))
                backoff = float((generation_params or {}).get("_backoff_initial", 0.5))
                backoff_max = float((generation_params or {}).get("_backoff_max", 4.0))
                attempt = 0
                last_exc = None
                while True:
                    try:
                        async with async_logging_context(
                            operation_name="provider.predict",
                            run_id=run_id,
                            trial_id=trial_id,
                            component_id=COMPONENT_ID,
                        ):  # type: ignore[arg-type]
                            from ...core.adapters.factory import AdapterFactory as _AF

                            temp_adapter = _AF().create(sig, adapter_format)
                            system_prompt = temp_adapter.get_system_prompt()
                            prediction = await provider.predict(
                                signature,
                                inputs={"text": text},
                                adapter_format=adapter_format,
                                system_prompt=system_prompt,
                                use_cache=use_cache,
                                generation_params=generation_params,
                            )
                        break
                    except Exception as e:  # noqa: BLE001
                        last_exc = e
                        msg = str(getattr(e, "message", "") or str(e)).lower()
                        status = getattr(e, "status_code", None)
                        retry_after = getattr(e, "retry_after", None)
                        recoverable = getattr(e, "recoverable", True)
                        is_429 = (status == 429) or ("rate limit" in msg) or ("429" in msg)
                        if attempt >= retries or not (recoverable or is_429):
                            raise
                        delay = float(retry_after or min(backoff * (2**attempt), backoff_max))
                        delay = delay * (0.8 + random.random() * 0.4)
                        await asyncio.sleep(delay)
                        attempt += 1
                total_latency += time.time() - t0l
                out = prediction.outputs or {}
                pred_val = out.get("category") if isinstance(out, dict) else None
                # Normalize for robust string comparison (common LLM variations)
                if isinstance(pred_val, str):
                    pred_val = pred_val.strip().lower()
                if isinstance(expected, str):
                    expected = expected.strip().lower()
                # Capture first mode telemetry
                if first_mode is None and prediction.metadata:
                    first_mode = {
                        "output_mode": prediction.metadata.get("output_mode"),
                        "mode_reason": prediction.metadata.get("mode_reason"),
                        "limit_clamps": prediction.metadata.get("limit_clamps", {}),
                    }
                # Accumulate usage
                if prediction.usage:
                    u = prediction.usage
                    usage_totals["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                    usage_totals["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
                    usage_totals["total_tokens"] += getattr(u, "total_tokens", 0) or 0
                    usage_totals["prompt_cost"] += getattr(u, "prompt_cost", 0.0) or 0.0
                    usage_totals["completion_cost"] += getattr(u, "completion_cost", 0.0) or 0.0
                    usage_totals["total_cost"] += getattr(u, "total_cost", 0.0) or 0.0

                # LLM judge (optional path)
                if use_judge and judge is not None:
                    jr = await judge.judge(answer=str(pred_val or ""), reference=str(expected))
                    judge_scores.append(jr.score)
                    judge_justifications.append(jr.justification)
                    for k in judge_usage_totals:
                        judge_usage_totals[k] += jr.usage.get(k, 0)
            except Exception as e:  # noqa: BLE001
                et = type(e).__name__
                errors[et] = errors.get(et, 0) + 1
            return expected, pred_val

        # Sequential or concurrent processing
        # Helper to run one evaluation pass over dataset
        async def _run_once() -> tuple[list[Any], list[Any], float, dict[str, int], dict[str, Any]]:
            _gold: list[Any] = []
            _preds: list[Any] = []
            _total_latency = 0.0
            _errors: dict[str, int] = {}
            _first_mode: dict[str, Any] | None = None
            items = list(dataset)
            if concurrency is None or concurrency <= 1:
                for idx, item in enumerate(items, start=1):
                    g, p = await _process_item(item)
                    _gold.append(g)
                    _preds.append(p)
                    if progress_every and (idx % progress_every == 0):
                        writer.write(
                            OptimizationEvent(
                                event_type=OptimizationEventType.TRIAL_PROGRESS,
                                run_id=run_id,
                                stage_id=stage_id,
                                trial_id=trial_id,
                                data={
                                    "component_id": COMPONENT_ID,
                                    "items": idx,
                                },
                            )
                        )
            else:
                import asyncio

                sem = asyncio.Semaphore(int(concurrency))

                async def _guarded(item: dict[str, Any]):
                    async with sem:
                        return await _process_item(item)

                tasks = [asyncio.create_task(_guarded(it)) for it in items]
                completed = 0
                for coro in asyncio.as_completed(tasks):
                    g, p = await coro
                    _gold.append(g)
                    _preds.append(p)
                    completed += 1
                    if progress_every and (completed % progress_every == 0):
                        writer.write(
                            OptimizationEvent(
                                event_type=OptimizationEventType.TRIAL_PROGRESS,
                                run_id=run_id,
                                stage_id=stage_id,
                                trial_id=trial_id,
                                data={
                                    "component_id": COMPONENT_ID,
                                    "items": completed,
                                },
                            )
                        )
            # Return placeholders for latency/errors/mode (already tracked outside)
            return _gold, _preds, 0.0, _errors, (first_mode or {})

        # Repeats for reliability
        repeats = max(1, int(repeats or 1))
        all_metrics: list[dict[str, float]] = []
        gold_all: list[Any] = []
        preds_all: list[Any] = []
        for _r in range(repeats):
            gold_pass, preds_pass, _, pass_errors, pass_mode = await _run_once()
            gold_all = gold_pass  # keep last pass for reference metrics like accuracy
            preds_all = preds_pass
            # Compute metric per-pass
            if metric.lower() in ("judge", "judge_score") and judge_scores:
                m = {"judge_score": sum(judge_scores) / max(1, len(judge_scores))}
            else:
                m = compute_metric(metric, gold_pass, preds_pass)
            all_metrics.append(m)

        # Aggregate metrics across repeats
        def _agg(values: list[float], method: str) -> float:
            if not values:
                return 0.0
            method = (method or "mean").lower()
            if method == "trimmed_mean":
                frac = float((aggregate or {}).get("trim_frac", 0.1))
                k = int(len(values) * frac)
                vals = sorted(values)[k : len(values) - k if len(values) - k > k else len(values)]
                return sum(vals) / max(1, len(vals))
            if method == "quantile":
                q = float((aggregate or {}).get("q", 0.5))
                vals = sorted(values)
                idx = min(len(vals) - 1, max(0, int(q * (len(vals) - 1))))
                return vals[idx]
            return sum(values) / len(values)

        # Compute metrics: for judge_score, average judge scores; also include accuracy as reference
        if repeats > 1:
            # Combine per-pass metrics by the requested aggregator on the first metric key
            metric_keys = list(all_metrics[0].keys()) if all_metrics else [metric]
            mkey = metric_keys[0]
            agg_method = (aggregate or {}).get("method", "mean") if aggregate else "mean"
            vals = [m.get(mkey, 0.0) for m in all_metrics]
            metrics = {mkey: _agg(vals, agg_method)}
        else:
            if use_judge and judge_scores:
                metrics = {"judge_score": sum(judge_scores) / max(1, len(judge_scores))}
            else:
                metrics = compute_metric(metric, gold_all, preds_all)
        # Fitness spec: default to the requested metric, maximize=True
        spec = FitnessSpec(
            metrics=[
                MetricSpec(
                    name=list(metrics.keys())[0] if metrics else metric, weight=1.0, maximize=True
                )
            ]
        )
        score, comps = compute_fitness_from_metrics(metrics, spec)
        details: dict[str, Any] = {
            "metrics": metrics,
            "fitness": score,
            "fitness_components": comps,
            "latency_ms_avg": (total_latency / max(1, n)) * 1000.0,
            "provider": {"provider": provider.provider_type.value, "model": provider.model},
            "output_mode": (first_mode or {}).get("output_mode"),
            "mode_reason": (first_mode or {}).get("mode_reason"),
            "limit_clamps": (first_mode or {}).get("limit_clamps", {}),
            "usage": {
                k: usage_totals[k] + (judge_usage_totals.get(k, 0) if use_judge else 0)
                for k in usage_totals
            },
            "errors": errors,
            "generation_params": dict(generation_params or {}),
            "adapter": adapter_format.value,
            "repeats": repeats,
            "aggregate": aggregate or {},
        }

        # Emit a lightweight evaluation result event for progress-only contexts
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_PROGRESS,
                run_id=run_id,
                stage_id=stage_id,
                trial_id=trial_id,
                data={
                    "component_id": COMPONENT_ID,
                    "items": n,
                    "metrics": metrics,
                },
            )
        )

        return score, details


__all__ = ["evaluate_dataset"]
