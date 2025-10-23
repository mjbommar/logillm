import json
from pathlib import Path

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers import PromptInstructionOptimizer, PromptOptimizationConfig


class _DummySignature(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_prompt_instruction_optimizer_mutation_and_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Create optimizer with a dummy provider placeholder; we'll monkeypatch _evaluate
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    cfg = PromptOptimizationConfig(
        adapter_format=AdapterFormat.JSON,
        max_trials=2,
        jsonl_path=str(tmp_path / "optim.jsonl"),
    )

    optimizer = PromptInstructionOptimizer(
        provider=_DummyProvider(),  # type: ignore[arg-type]
        signature=_DummySignature,
        categories=["billing", "technical", "account", "general"],
        config=cfg,
    )

    # Monkeypatch evaluator to avoid LLM calls
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        instructions = kwargs.get("instructions", "")
        score = 0.4 if "Choose ONLY" not in instructions else 0.8
        metric = kwargs.get("metric", "accuracy")
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock-model"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    # Run
    dataset = [
        {"text": "Payment failed", "category": "billing"},
        {"text": "App crashes", "category": "technical"},
    ]

    result = await optimizer.optimize(
        dataset=dataset,
        metric="accuracy",
        initial_instructions="Label the support ticket.",
        debug_print=False,
    )

    assert 0.79 < result["best_score"] <= 1.0
    assert "Choose ONLY" in result["best_instructions"]

    # Validate JSONL events written
    lines = (tmp_path / "optim.jsonl").read_text().strip().splitlines()
    # Should include RUN_START, TRIAL_RESULT baseline, TRIAL_MUTATIONS, TRIAL_RESULT mutated, RUN_END
    event_types = [json.loads(l)["event_type"] for l in lines]
    assert event_types[0] == "optimization_run_start"
    assert "trial_evaluation_result" in event_types
    assert "trial_mutations_applied" in event_types
    assert event_types[-1] == "optimization_run_end"
