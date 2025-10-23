from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..base import Optimizer as _Opt, OptimizationResult
from ..budget.types import Budget
from ..evaluate import DatasetEvaluator
from ..objectives.objective import Objective
from ..propose.grounded_proposer import GroundedInstructionProposer


@dataclass
class StageResult:
    """Lightweight record of a stage execution."""

    name: str
    best_fitness: float
    metadata: dict[str, Any]


class SequentialOptimizerRunner:
    """Run multiple optimizers back-to-back on the same module/dataset/objective.

    Each stage receives its own budget. The module is updated after each stage
    with the previous stage's optimized module. The final return is the last
    stage's OptimizationResult with an added metadata field `stages` summarizing
    all stage-level results.
    """

    def __init__(self, stages: list[tuple[Any, Budget]]):
        self.stages = list(stages)

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
    ) -> OptimizationResult:
        cur = module
        stage_summaries: list[StageResult] = []
        last_res: OptimizationResult | None = None
        for opt, budget in self.stages:
            res = opt.run(module=cur, dataset=dataset, objective=objective, budget=budget)
            stage_summaries.append(
                StageResult(
                    name=opt.__class__.__name__,
                    best_fitness=res.best_fitness,
                    metadata=dict(res.metadata),
                )
            )
            cur = res.optimized_module
            last_res = res
        if last_res is None:  # pragma: no cover - defensive
            raise RuntimeError("No stages to run")
        # Attach stage summaries
        last_res.metadata.setdefault("stages", [s.__dict__ for s in stage_summaries])
        return last_res


__all__ = ["SequentialOptimizerRunner", "StageResult"]


class InstructionBayesPipeline:
    """MIPRO-lite: propose instructions, select best, then tune parameters via Bayesian search.

    Stages:
      1) Provider-backed (or heuristic) instruction proposals -> evaluate -> pick best.
      2) Run a parameter tuner optimizer (e.g., BayesianParameterTuner) over hyperparameters.
    """

    def __init__(self, *, provider: Any | None = None, tuner: Any | None = None):
        self.proposer = GroundedInstructionProposer(provider=provider)
        if tuner is None:
            from ..parameters import BayesianParameterTuner

            tuner = BayesianParameterTuner(space={"temperature": (0.0, 1.5), "top_p": (0.5, 1.0)})
        self.tuner = tuner

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
        budget: Budget,
        max_trials: int | None = None,
    ) -> OptimizationResult:
        # Stage 1: propose-evaluate-select
        proposals = self.proposer.propose(n=5, dataset=list(dataset), module=module)
        evaluator = DatasetEvaluator(objective)
        trials = []
        best_idx = -1
        best_fit = float("-inf")
        for idx, cand in enumerate(proposals):
            candidate_module = _Opt._apply_mutations(module, cand.mutations)
            res = evaluator.evaluate(module=candidate_module, dataset=dataset, objective=objective)
            res.trial.id = cand.id
            res.trial.mutations = cand.mutations
            trials.append(res)
            if res.fitness > best_fit:
                best_fit = res.fitness
                best_idx = idx
        if best_idx < 0:
            # fallback to baseline
            res = evaluator.evaluate(module=module, dataset=dataset, objective=objective)
            best_idx = 0
            trials.append(res)
        # Stage 2: Bayesian hyperparameter tuning on top of best instruction
        best = trials[best_idx]
        module2 = _Opt._apply_mutations(module, best.trial.mutations)
        res2 = self.tuner.run(module=module2, dataset=dataset, objective=objective, budget=budget, max_trials=max_trials)
        # Carry forward trials
        res2.trials = [*trials, *res2.trials]
        res2.metadata.setdefault("stages", [
            {"name": "ProposeEvaluateSelect", "proposals": len(proposals)},
            {"name": self.tuner.__class__.__name__, "trials": len(res2.trials)},
        ])
        return res2


__all__.append("InstructionBayesPipeline")


class DemoInstructionBayesPipeline:
    """MIPRO-like sequence: bootstrap demos → select instruction → tune params.

    - Stage 1: BootstrappedDemoSelector creates a small demo bank from dataset.
    - Stage 2: GroundedInstructionProposer proposes instructions; evaluate and pick best.
    - Stage 3: Parameter tuner (defaults to Bayesian) tunes temperature/top_p.
    """

    def __init__(self, *, k: int = 3, provider: Any | None = None, tuner: Any | None = None):
        from ..demos.bootstrapped_demo_selector import BootstrappedDemoSelector

        self.demo_selector = BootstrappedDemoSelector(k=k)
        self.proposer = GroundedInstructionProposer(provider=provider)
        if tuner is None:
            from ..parameters import BayesianParameterTuner

            tuner = BayesianParameterTuner(space={"temperature": (0.0, 1.5), "top_p": (0.5, 1.0)})
        self.tuner = tuner

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
        budget: Budget,
        max_trials: int | None = None,
    ) -> OptimizationResult:
        # Stage 1: bootstrap demos (provider-optional; works with custom modules)
        demo_res = self.demo_selector.run(module=module, dataset=dataset, objective=objective, budget=budget)
        mod1 = demo_res.optimized_module

        # Stage 2: propose instructions, evaluate, pick best
        proposals = self.proposer.propose(n=5, dataset=list(dataset), module=mod1)
        evaluator = DatasetEvaluator(objective)
        trials = []
        best_idx = -1
        best_fit = float("-inf")
        for idx, cand in enumerate(proposals):
            candidate_module = _Opt._apply_mutations(mod1, cand.mutations)
            res = evaluator.evaluate(module=candidate_module, dataset=dataset, objective=objective)
            res.trial.id = cand.id
            res.trial.mutations = cand.mutations
            trials.append(res)
            if res.fitness > best_fit:
                best_fit = res.fitness
                best_idx = idx
        if best_idx < 0:
            res = evaluator.evaluate(module=mod1, dataset=dataset, objective=objective)
            best_idx = 0
            trials.append(res)
        best = trials[best_idx]
        mod2 = _Opt._apply_mutations(mod1, best.trial.mutations)

        # Stage 3: parameter tuning
        res2 = self.tuner.run(module=mod2, dataset=dataset, objective=objective, budget=budget, max_trials=max_trials)
        res2.trials = [*demo_res.trials, *trials, *res2.trials]
        res2.metadata.setdefault(
            "stages",
            [
                {"name": "BootstrappedDemoSelector", "selected": len(getattr(mod1, "metadata", {}).get("demos_selected", []))},
                {"name": "ProposeEvaluateSelect", "proposals": len(proposals)},
                {"name": self.tuner.__class__.__name__, "trials": len(res2.trials)},
            ],
        )
        return res2


__all__.append("DemoInstructionBayesPipeline")
