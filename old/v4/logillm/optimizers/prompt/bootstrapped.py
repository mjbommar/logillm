from __future__ import annotations

import random
import string
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ...core.adapters.factory import AdapterFactory
from ...core.modules.explain import Explain, ExplainConfig
from ...core.signatures.base import Signature
from ...logging import get_logger
from ...providers.base import BaseProvider
from ..base.events import component_id, stage_span
from ..observability import (
    OptimizationEvent,
    OptimizationEventType,
    OptimizationJSONLWriter,
    TrialCard,
    build_reproduce_recipe,
    compute_dataset_hash,
)
from ..propose.examples import bootstrap_examples, bootstrap_examples_learned
from ..propose.instructions import propose_instruction_clarify
from .instruction import PromptOptimizationConfig

logger = get_logger(__name__)


@dataclass
class BootstrappingConfig(PromptOptimizationConfig):
    max_new_examples: int = 8
    balance_by_category: bool = True
    use_learn_module: bool = True


class BootstrappedPromptOptimizer:
    """Prompt optimizer that also bootstraps new examples.

    - Starts with a baseline prompt and dataset.
    - Mutates the prompt using simple clarity rules.
    - Bootstraps synthetic examples by paraphrasing originals to improve coverage.
    - Emits detailed, masked JSONL events per OBSERVABILITY_OPTIMIZERS.md.
    - Prints prompt updates and rationale.
    """

    def __init__(
        self,
        provider: BaseProvider,
        signature: type[Signature],
        categories: list[str],
        config: BootstrappingConfig | None = None,
    ) -> None:
        self.provider = provider
        self.signature_cls = signature
        self.categories = list(categories)
        self.cfg = config or BootstrappingConfig()
        self.writer = OptimizationJSONLWriter(self.cfg.jsonl_path)
        random.seed(self.cfg.random_seed)

        sig_instance = self.signature_cls()
        self.adapter = AdapterFactory().create(sig_instance, self.cfg.adapter_format)
        self.explainer = Explain(ExplainConfig(detail_level="medium"))

    def _run_id(self) -> str:
        return self._rand_id(prefix="run")

    def _trial_id(self) -> str:
        return self._rand_id(prefix="trial")

    @staticmethod
    def _rand_id(prefix: str) -> str:
        suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
        return f"{prefix}_{suffix}"

    async def optimize(
        self,
        dataset: list[dict[str, Any]],
        *,
        metric: str = "accuracy",
        initial_instructions: str = "Label the support ticket.",
        debug_print: bool = True,
    ) -> dict[str, Any]:
        run_id = self._run_id()
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=run_id,
                data={
                    "objective": metric,
                    "dataset_size": len(dataset),
                },
            )
        )

        # Baseline trial
        baseline_trial_id = self._trial_id()
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=baseline_trial_id,
                data={"proposed_by": "baseline", "changes": []},
            )
        )
        t0 = time.time()
        # evaluate baseline
        self._set_signature_instructions(initial_instructions)
        from ..evaluate.dataset import evaluate_dataset

        baseline_score, baseline_details = await evaluate_dataset(
            writer=self.writer,
            run_id=run_id,
            trial_id=baseline_trial_id,
            provider=self.provider,
            signature=self.signature_cls,
            dataset=dataset,
            adapter_format=self.cfg.adapter_format,
            metric=metric,
            instructions=initial_instructions,
        )
        t1 = time.time()

        baseline_card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=baseline_trial_id,
            parent_trial_id=None,
            applied_changes=[],
            metrics=baseline_details.get("metrics", {}),
            fitness=baseline_score,
            usage=baseline_details.get("usage", {}),
            latency_ms_avg=baseline_details.get("latency_ms_avg"),
            errors=baseline_details.get("errors", {}),
            provider=baseline_details.get("provider", {}),
            adapter=self.cfg.adapter_format.value,
            output_mode=baseline_details.get("output_mode"),
            mode_reason=baseline_details.get("mode_reason"),
            limit_clamps=baseline_details.get("limit_clamps", {}),
            notes="Baseline evaluation",
        )
        from dataclasses import asdict

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=baseline_trial_id,
                data={"trial_card": asdict(baseline_card), "duration_ms": (t1 - t0) * 1000.0},
            )
        )
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=baseline_trial_id,
                data={"status": "completed"},
            )
        )

        best_score = baseline_score
        best_instructions = initial_instructions
        trials: list[dict[str, Any]] = [
            {
                "trial_id": baseline_trial_id,
                "score": baseline_score,
                "instructions": initial_instructions,
                "details": baseline_details,
            }
        ]

        # Prompt mutation
        proposal_instr = propose_instruction_clarify(
            target=self.signature_cls.__name__,
            from_text=initial_instructions,
            categories=self.categories,
            dataset=dataset,
        )
        mutated_instructions = proposal_instr.artifacts.get("instructions", initial_instructions)
        rationale = proposal_instr.rationale or ""
        propose_stage_id = self._trial_id()
        with stage_span(
            writer=self.writer,
            run_id=run_id,
            stage_type="propose.instructions",
            component=propose_instruction_clarify,
            stage_id=propose_stage_id,
            config_snapshot={"adapter_format": self.cfg.adapter_format.value},
        ):
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_MUTATIONS,
                    run_id=run_id,
                    stage_id=propose_stage_id,
                    trial_id=baseline_trial_id,
                    data={
                        "component_id": component_id(propose_instruction_clarify),
                        "changes": [m.__dict__ for m in proposal_instr.mutations],
                    },
                )
            )

        if debug_print:
            print("--- Prompt Update ---")
            print("Reason:", rationale)
            print("Before:", initial_instructions)
            print("After:", mutated_instructions)

        # Bootstrap examples (proposer helper)
        examples_stage_id = self._trial_id()
        if self.cfg.use_learn_module:
            proposal_ex = bootstrap_examples_learned(
                dataset,
                categories=self.categories,
                max_new=self.cfg.max_new_examples,
                balance=self.cfg.balance_by_category,
            )
        else:
            proposal_ex = bootstrap_examples(
                dataset,
                categories=self.categories,
                max_new=self.cfg.max_new_examples,
                balance=self.cfg.balance_by_category,
            )
        bootstrapped = proposal_ex.artifacts.get("examples", [])
        if bootstrapped:
            from_ref = {"count": len(dataset)}
            to_ref = {"count": len(dataset) + len(bootstrapped), "added": len(bootstrapped)}
            with stage_span(
                writer=self.writer,
                run_id=run_id,
                stage_type="propose.examples",
                component=bootstrap_examples_learned
                if self.cfg.use_learn_module
                else bootstrap_examples,
                stage_id=examples_stage_id,
                config_snapshot={
                    "max_new": self.cfg.max_new_examples,
                    "balance": self.cfg.balance_by_category,
                },
            ):
                self.writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_MUTATIONS,
                        run_id=run_id,
                        stage_id=examples_stage_id,
                        trial_id=baseline_trial_id,
                        data={
                            "component_id": component_id(
                                bootstrap_examples_learned
                                if self.cfg.use_learn_module
                                else bootstrap_examples
                            ),
                            "changes": [m.__dict__ for m in proposal_ex.mutations],
                        },
                    )
                )
            if debug_print:
                print(
                    f"Bootstrapped {len(bootstrapped)} new examples. Rationale: {proposal_ex.rationale}"
                )
            dataset = dataset + bootstrapped

        # Evaluate mutated prompt on augmented dataset
        mutated_trial_id = self._trial_id()
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=mutated_trial_id,
                data={
                    "proposed_by": component_id(propose_instruction_clarify),
                    "changes": [m.__dict__ for m in proposal_instr.mutations],
                },
            )
        )
        t2 = time.time()
        from ..evaluate.dataset import evaluate_dataset as _eval

        self._set_signature_instructions(mutated_instructions)
        mutated_score, mutated_details = await _eval(
            writer=self.writer,
            run_id=run_id,
            trial_id=mutated_trial_id,
            provider=self.provider,
            signature=self.signature_cls,
            dataset=dataset,
            adapter_format=self.cfg.adapter_format,
            metric=metric,
            instructions=mutated_instructions,
        )
        t3 = time.time()

        mutated_card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=mutated_trial_id,
            parent_trial_id=baseline_trial_id,
            applied_changes=proposal_instr.mutations,
            metrics=mutated_details.get("metrics", {}),
            fitness=mutated_score,
            usage=mutated_details.get("usage", {}),
            latency_ms_avg=mutated_details.get("latency_ms_avg"),
            errors=mutated_details.get("errors", {}),
            provider=mutated_details.get("provider", {}),
            adapter=self.cfg.adapter_format.value,
            output_mode=mutated_details.get("output_mode"),
            mode_reason=mutated_details.get("mode_reason"),
            limit_clamps=mutated_details.get("limit_clamps", {}),
            notes="Mutated instructions with bootstrapped data",
        )
        from dataclasses import asdict as _asdict

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=mutated_trial_id,
                data={"trial_card": _asdict(mutated_card), "duration_ms": (t3 - t2) * 1000.0},
            )
        )
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_END,
                run_id=run_id,
                trial_id=mutated_trial_id,
                data={"status": "completed"},
            )
        )

        trials.append(
            {
                "trial_id": mutated_trial_id,
                "score": mutated_score,
                "instructions": mutated_instructions,
                "details": mutated_details,
            }
        )

        if mutated_score >= best_score:
            best_score = mutated_score
            best_instructions = mutated_instructions

        # End run
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_END,
                run_id=run_id,
                data={
                    "best_score": best_score,
                    "improvement_vs_baseline": best_score - baseline_score,
                    "reproduce_recipe": build_reproduce_recipe(
                        provider=self.provider,
                        signature_name=self.signature_cls.__name__,
                        adapter=self.cfg.adapter_format.value,
                        instructions=best_instructions,
                        dataset_hash=compute_dataset_hash(dataset),
                        generation_params=None,
                        applied_changes=proposal_instr.mutations,
                    ),
                },
            )
        )

        return {"best_instructions": best_instructions, "best_score": best_score, "trials": trials}

    def _propose_instruction_update(
        self, base: str, labels: list[str], dataset: list[dict[str, Any]]
    ) -> tuple[str, str]:
        """Instruction update with rationale using Explain module."""
        cats = ", ".join(labels)
        updated = (
            "You are a classifier. Label the support ticket into exactly one category.\n"
            f"Choose ONLY from: {cats}.\n"
            "Return a JSON object with field 'category' set to the chosen category."
        )
        # Use Explain to craft rationale referencing dataset balance
        counts = Counter(d.get("category") for d in dataset if d.get("category"))
        imbalance_note = "; ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        steps = self.explainer.explain_task(
            task="improve classification prompt clarity",
            context={"categories": labels, "dataset_balance": imbalance_note},
        )
        reason_lines = [s.outcome or s.description for s in steps[:2]]
        rationale = (
            "Make allowed categories explicit and constrain output to JSON; "
            "ground the decision in dataset balance. " + " ".join(reason_lines)
        )
        return updated, rationale

    def _set_signature_instructions(self, instructions: str) -> None:
        try:
            inst = self.signature_cls()
            inst.instructions = instructions
        except Exception:
            pass


__all__ = ["BootstrappedPromptOptimizer", "BootstrappingConfig"]
