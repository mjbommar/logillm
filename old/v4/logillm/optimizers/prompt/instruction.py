from __future__ import annotations

import random
import string
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ...core.adapters.factory import AdapterFactory
from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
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
from ..propose.instructions import (
    propose_instruction_clarify,
    propose_instruction_reasoning,
    propose_instruction_strict,
)

logger = get_logger(__name__)


@dataclass
class PromptOptimizationConfig:
    adapter_format: AdapterFormat = AdapterFormat.JSON
    max_trials: int = 2  # baseline + one mutated
    random_seed: int = 42
    jsonl_path: str = "logs/optim.jsonl"
    families: Sequence[str] = ("clarify",)


class PromptInstructionOptimizer:
    """A minimal prompt-instruction optimizer for classification.

    - Uses a classification signature with one text input and one category output.
    - Runs a baseline prompt, then proposes a clearer prompt using simple rules
      and (optionally) Explain-like reasoning in the future iterations.
    - Emits observable events per OBSERVABILITY_OPTIMIZERS.md.
    """

    def __init__(
        self,
        provider: BaseProvider,
        signature: type[Signature],
        categories: list[str],
        config: PromptOptimizationConfig | None = None,
    ) -> None:
        self.provider = provider
        self.signature_cls = signature
        self.categories = list(categories)
        self.cfg = config or PromptOptimizationConfig()
        self.writer = OptimizationJSONLWriter(self.cfg.jsonl_path)
        random.seed(self.cfg.random_seed)

        # Prepare an adapter for instruction rendering
        # We rely on provider.get_adapter under the hood during predict, too.
        sig_instance = self.signature_cls()
        self.adapter = AdapterFactory().create(sig_instance, self.cfg.adapter_format)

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
        dataset: Iterable[dict[str, Any]],
        *,
        metric: str = "accuracy",
        initial_instructions: str = "Label the support ticket.",
        debug_print: bool = True,
    ) -> dict[str, Any]:
        """Run a simple baseline+mutate optimization for classification.

        Returns a result dict containing best_instructions, best_score, and trials.
        """
        run_id = self._run_id()
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=run_id,
                data={
                    "objective": metric,
                    "dataset_size": len(list(dataset)) if hasattr(dataset, "__len__") else None,
                },
            )
        )

        # Trial 1: baseline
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
        # Import here to allow tests to monkeypatch module function
        from ..evaluate import dataset as _eval_mod

        baseline_score, baseline_details = await _eval_mod.evaluate_dataset(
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
            generation_params=baseline_details.get("generation_params", {}),
        )
        from dataclasses import asdict

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=baseline_trial_id,
                data={
                    "trial_card": asdict(baseline_card),
                    "duration_ms": (t1 - t0) * 1000.0,
                },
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
        trials = [
            {
                "trial_id": baseline_trial_id,
                "score": baseline_score,
                "instructions": initial_instructions,
                "details": baseline_details,
            }
        ]

        # Mutated trials from selected proposal families
        families = list(self.cfg.families or ("clarify",))
        max_mut = max(0, int(self.cfg.max_trials) - 1)
        family_queue = []
        for fam in families:
            fam = (fam or "").strip().lower()
            if fam == "clarify":
                family_queue.append(
                    (
                        propose_instruction_clarify,
                        {
                            "target": self.signature_cls.__name__,
                            "from_text": initial_instructions,
                            "categories": self.categories,
                        },
                    )
                )
            elif fam == "reasoning":
                family_queue.append(
                    (
                        propose_instruction_reasoning,
                        {
                            "target": self.signature_cls.__name__,
                            "from_text": initial_instructions,
                            "categories": self.categories,
                        },
                    )
                )
            elif fam == "strict":
                family_queue.append(
                    (
                        propose_instruction_strict,
                        {
                            "target": self.signature_cls.__name__,
                            "from_text": initial_instructions,
                            "categories": self.categories,
                        },
                    )
                )

        for idx, (component, kwargs) in enumerate(family_queue[:max_mut], start=1):
            stage_id = self._trial_id()
            with stage_span(
                writer=self.writer,
                run_id=run_id,
                stage_type="propose.instructions",
                component=component,
                stage_id=stage_id,
                config_snapshot={
                    "adapter_format": self.cfg.adapter_format.value,
                    "family": families[idx - 1] if idx - 1 < len(families) else None,
                },
            ):
                proposal = component(**kwargs)
                mutated_instructions = proposal.artifacts.get("instructions", initial_instructions)
                rationale = proposal.rationale or ""
                self.writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_MUTATIONS,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=baseline_trial_id,
                        data={
                            "component_id": component_id(component),
                            "changes": [m.__dict__ for m in proposal.mutations],
                        },
                    )
                )

            mutated_trial_id = self._trial_id()
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_START,
                    run_id=run_id,
                    trial_id=mutated_trial_id,
                    data={
                        "proposed_by": component_id(component),
                        "changes": [m.__dict__ for m in proposal.mutations],
                    },
                )
            )
            if debug_print:
                print("--- Prompt Update ---")
                print("Reason:", rationale)
                print("Before:", initial_instructions)
                print("After:", mutated_instructions)

            t2 = time.time()
            self._set_signature_instructions(mutated_instructions)
            from ..evaluate import dataset as _eval_mod2

            mutated_score, mutated_details = await _eval_mod2.evaluate_dataset(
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
                applied_changes=proposal.mutations,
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
                notes="Mutated instructions evaluation",
                generation_params=mutated_details.get("generation_params", {}),
            )
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_RESULT,
                    run_id=run_id,
                    trial_id=mutated_trial_id,
                    data={
                        "trial_card": asdict(mutated_card),
                        "duration_ms": (t3 - t2) * 1000.0,
                    },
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
                        dataset_hash=compute_dataset_hash(
                            list(dataset) if hasattr(dataset, "__len__") else list(dataset)
                        ),
                        generation_params=None,
                        applied_changes=(proposal.mutations if self.cfg.max_trials >= 2 else []),
                    ),
                },
            )
        )

        return {
            "best_instructions": best_instructions,
            "best_score": best_score,
            "trials": trials,
        }

    def _set_signature_instructions(self, instructions: str) -> None:
        # Store default instructions for the signature class if supported
        # Signatures can override in adapter; this keeps compatibility
        try:
            inst = self.signature_cls()
            inst.instructions = instructions
        except Exception:
            pass


__all__ = ["PromptInstructionOptimizer", "PromptOptimizationConfig"]
