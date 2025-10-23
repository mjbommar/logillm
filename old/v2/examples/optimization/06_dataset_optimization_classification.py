"""
Dataset Optimization (support ticket classification, hard mode)

What it shows
- Demonstrates dataset splits (train/test/holdout) and hard/easy scoring modes.
- Optionally stages prompt-template tuning then parameter tuning to illustrate improvement.
- Prints baseline and per-trial improvements; writes JSONL optimization logs.

Run
- uv run --with openai python examples/optimization/06_dataset_optimization_classification.py
- Requires OPENAI_API_KEY; optional LOGILLM_MODEL; LOGILLM_HARD=1 by default
- Writes logs to logs/optim_dataset.jsonl
"""
import asyncio
import json
import os
from typing import Any

from logillm.core.predict import Predict
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.core.adapters.chat import ChatAdapter
from logillm.optimizers.parameters.parameter_tuner import BayesianParameterTuner
from logillm.optimizers.prompt.prompt_template_tuner import PromptTemplateTuner
from logillm.optimizers.pipelines.core import SequentialOptimizationPipeline
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection
from logillm.optimizers.budget.types import Budget
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


ALLOWED = {"billing", "technical", "sales", "support"}
ALLOWED_UP = {"BILLING", "TECHNICAL", "SALES", "SUPPORT"}
HARD_MODE = os.getenv("LOGILLM_HARD", "1") == "1"  # default: hard mode ON for learning value


def normalize(label: str | None) -> str:
    if not label:
        return ""
    s = str(label).strip().lower()
    # technical first to avoid mis-mapping 'tech support' -> 'support'
    if s in {"tech", "technical issue", "technical support", "tech support"}:
        return "technical"
    if s in {"billing issue", "invoice", "charge", "billing support"}:
        return "billing"
    # sales/support synonyms — in HARD_MODE, do not normalize these to force improvement via better prompts
    if not HARD_MODE:
        # sales synonyms
        if s in {"sales", "sales inquiry", "sales question", "pricing", "price", "quote", "plan"}:
            return "sales"
        if ("pricing" in s) or ("price" in s) or ("sales" in s):
            return "sales"
        # support (non-technical)
        if s in {"support", "customer support", "help", "assistance"}:
            return "support"
        if "support" in s and "tech" not in s:
            return "support"
    return s


def accuracy_scorer(*, y_pred, y_true, item):
    if HARD_MODE:
        # Hard mode: require exact uppercase canonical tokens (no normalization)
        pred_raw = (y_pred or {}).get("category")
        pred = str(pred_raw).strip() if pred_raw is not None else ""
        true_raw = (y_true or {}).get("category")
        true_up = str(true_raw).strip().upper() if true_raw is not None else ""
        if pred not in ALLOWED_UP:
            return 0.0
        return 1.0 if pred == true_up else 0.0
    else:
        pred = normalize((y_pred or {}).get("category"))
        true = normalize((y_true or {}).get("category"))
        if pred not in ALLOWED:
            return 0.0
        return 1.0 if pred == true else 0.0


async def main() -> None:
    model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
    provider = create_provider("openai", model=model)
    register_provider(provider, set_default=True)

    dataset = read_jsonl("examples/datasets/classification.jsonl")
    # Hard mode: demonstrate a useful improvement by starting with a weaker setup
    if HARD_MODE:
        mod = Predict("text -> category: str", adapter=ChatAdapter(), config={"temperature": 1.3, "top_p": 1.0})
        labels = sorted({(item.get("outputs", {}) or {}).get("category", "") for item in dataset if (item.get("outputs") or {}).get("category")})
        # Minimal/weak instruction (no explicit label enumeration)
        mod.signature.instructions = "Summarize the issue and suggest which team should handle it."
    else:
        mod = Predict("text -> category: str", adapter=JSONAdapter())
        # Enumerate label set in the instruction to improve generalization across splits
        labels = sorted({(item.get("outputs", {}) or {}).get("category", "") for item in dataset if (item.get("outputs") or {}).get("category")})
        if labels:
            mod.signature.instructions = (
                "You are a precise classifier. Return JSON with key 'category' "
                f"whose value is one of: {', '.join(labels)}."
            )
    objective = Objective(
        metrics=[MetricSpec(name="accuracy", direction=MetricDirection.MAXIMIZE, scorer=accuracy_scorer, aggregator=lambda xs: sum(xs)/len(xs))]
    )
    # Register JSONL optimization logger
    register_jsonl_logger(
        "logs/optim_dataset.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False
    )

    # Train/Test/Holdout split (simple slice for demo)
    n = len(dataset)
    train = dataset[: max(2, int(0.5 * n))]
    test = dataset[max(2, int(0.5 * n)) : max(3, int(0.75 * n))]
    holdout = dataset[max(3, int(0.75 * n)) :]

    print("\n=== Dataset Optimization (Train/Test/Holdout) ===")
    if labels:
        print("Label set:", labels)

    # Optional baseline evaluation first (especially useful in hard mode)
    from logillm.optimizers.evaluate.dataset_evaluator import DatasetEvaluator
    evaluator = DatasetEvaluator(objective)
    if HARD_MODE:
        base_train = evaluator.evaluate(module=mod, dataset=train, objective=objective)
        base_test = evaluator.evaluate(module=mod, dataset=test, objective=objective) if test else None
        base_hold = evaluator.evaluate(module=mod, dataset=holdout, objective=objective) if holdout else None
        print("Baseline train:", base_train.fitness, base_train.metrics)
        if base_test:
            print("Baseline test:", base_test.fitness, base_test.metrics)
        if base_hold:
            print("Baseline holdout:", base_hold.fitness, base_hold.metrics)

    if HARD_MODE:
        # In hard mode, run stages explicitly to show improvement and early stopping clearly
        prompt_catalog = [
            # Intentionally poor: enforces lowercase, which will fail the hard-mode scorer
            (
                "Classify the ticket"
            ),
            # Strong: enforce uppercase canonical tokens and explicit field name
            (
                "Classify the support ticket with exactly one label.",
            ),
            (
                "You are a precise classifier. Reply strictly with 'category: BILLING|TECHNICAL|SALES|SUPPORT'."
            ),
        ]
        prompt_stage = PromptTemplateTuner(catalog=prompt_catalog, verbose=True)
        prompt_res = prompt_stage.run(
            module=mod,
            dataset=train,
            objective=objective,
            budget=Budget(),
            max_trials=5,
        )
        # Now tune params on the best instruction, with aggressive early stop
        param_stage = BayesianParameterTuner(
            space={"temperature": (0.0, 1.2), "top_p": (0.5, 1.0)},
            n_warmup=4,
            n_candidates=40,
            verbose=True,
        )
        train_res = param_stage.run(
            module=prompt_res.optimized_module,
            dataset=train,
            objective=objective,
            budget=Budget(),
            max_trials=8,
        )
        # Prepend prompt trials so we print full story below
        train_res.trials = [*prompt_res.trials, *train_res.trials]
    else:
        tuner = BayesianParameterTuner(
            space={"temperature": (0.0, 1.2), "top_p": (0.5, 1.0)}, n_warmup=4, n_candidates=40, verbose=True
        )
        train_res = tuner.run(
            module=mod,
            dataset=train,
            objective=objective,
            budget=Budget(),
            max_trials=8,
        )
    print(f"Dataset sizes -> train={len(train)}, test={len(test)}, holdout={len(holdout)}")

    def extract_params(muts: list[dict[str, Any]] | list) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for m in muts:
            kind = getattr(m, "kind", None) or (m.get("kind") if isinstance(m, dict) else None)
            payload = getattr(m, "payload", None) or (m.get("payload") if isinstance(m, dict) else {})
            if kind == "parameter":
                params.update(payload or {})
        return params

    for i, tr in enumerate(train_res.trials, 1):
        params = extract_params(getattr(tr.trial, "mutations", []))
        print(f"- Train Trial {i} id={tr.trial.id} fitness={tr.fitness:.4f} metrics={tr.metrics}")
        print("  params:", params)

    print("Best train fitness:", train_res.best_fitness)
    # Evaluate the best module on test and holdout splits
    if test:
        test_res = evaluator.evaluate(module=train_res.optimized_module, dataset=test, objective=objective)
        print("Test fitness:", test_res.fitness, "metrics:", test_res.metrics)
        if HARD_MODE and base_test:
            print("Improvement (test):", round(test_res.fitness - base_test.fitness, 4))
    else:
        print("Test split is empty; skipping.")
    if holdout:
        holdout_res = evaluator.evaluate(module=train_res.optimized_module, dataset=holdout, objective=objective)
        print("Holdout fitness:", holdout_res.fitness, "metrics:", holdout_res.metrics)
        if HARD_MODE and base_hold:
            print("Improvement (holdout):", round(holdout_res.fitness - base_hold.fitness, 4))
    else:
        print("Holdout split is empty; skipping.")


if __name__ == "__main__":
    asyncio.run(main())
