from pathlib import Path

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.optimizers import BootstrappedPromptOptimizer, BootstrappingConfig


class _DummySignature(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_bootstrap_optimizer_mutation_and_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    cfg = BootstrappingConfig(
        adapter_format=AdapterFormat.JSON,
        max_trials=2,
        jsonl_path=str(tmp_path / "optim.jsonl"),
        max_new_examples=4,
    )

    optimizer = BootstrappedPromptOptimizer(
        provider=_DummyProvider(),  # type: ignore[arg-type]
        signature=_DummySignature,
        categories=["billing", "technical", "account", "general"],
        config=cfg,
    )

    # Monkeypatch evaluator to avoid LLM calls
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        instructions = kwargs.get("instructions", "")
        dataset = kwargs.get("dataset", [])
        metric = kwargs.get("metric", "accuracy")
        base = 0.4
        if "Choose ONLY" in instructions:
            base += 0.3
        size_bonus = min(0.3, (len(list(dataset)) - 2) * 0.05)
        score = min(1.0, base + size_bonus)
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock-model"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    dataset = [
        {"text": "Payment failed", "category": "billing"},
        {"text": "App crashes", "category": "technical"},
    ]

    res = await optimizer.optimize(
        dataset=list(dataset),
        metric="accuracy",
        initial_instructions="Label the support ticket.",
        debug_print=False,
    )

    assert res["best_score"] > 0.6
    assert "best_instructions" in res and isinstance(res["best_instructions"], str)

    # Validate JSONL contains events for prompt change and examples change
    lines = (tmp_path / "optim.jsonl").read_text().strip().splitlines()
    assert any("trial_mutations_applied" in line for line in lines)
    # At least one examples change present
    assert any('"type": "examples"' in line for line in lines)
