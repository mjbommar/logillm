import json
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
async def test_bootstrap_learned_rationale_contains_learned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class _DummyProvider:
        provider_type = type("PT", (), {"value": "mock"})()
        model = "mock-model"

    cfg = BootstrappingConfig(
        adapter_format=AdapterFormat.JSON,
        max_trials=2,
        jsonl_path=str(tmp_path / "optim.jsonl"),
        max_new_examples=3,
        use_learn_module=True,
    )

    optimizer = BootstrappedPromptOptimizer(
        provider=_DummyProvider(),  # type: ignore[arg-type]
        signature=_DummySignature,
        categories=["billing", "technical", "account", "general"],
        config=cfg,
    )

    # Monkeypatch evaluator
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        metric = kwargs.get("metric", "accuracy")
        dataset = kwargs.get("dataset", [])
        base = 0.5
        size_bonus = min(0.3, (len(list(dataset)) - 3) * 0.05)
        score = min(1.0, base + size_bonus)
        return score, {
            "metrics": {metric: score},
            "provider": {"provider": "mock", "model": "mock-model"},
        }

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    dataset = [
        {"text": "Payment failed", "category": "billing"},
        {"text": "App crashes", "category": "technical"},
        {"text": "Forgot password", "category": "account"},
        {"text": "Where is phone support?", "category": "general"},
    ]

    await optimizer.optimize(
        dataset=list(dataset),
        metric="accuracy",
        initial_instructions="Label the support ticket.",
        debug_print=False,
    )

    lines = (tmp_path / "optim.jsonl").read_text().strip().splitlines()
    changes = [json.loads(l) for l in lines if "trial_mutations_applied" in l]
    # Find examples mutation and check rationale mentions 'learned'
    has_learned = False
    for c in changes:
        for ch in c.get("data", {}).get("changes", []):
            if (
                ch.get("type") == "examples"
                and isinstance(ch.get("rationale"), str)
                and "learned" in ch.get("rationale")
            ):
                has_learned = True
    assert has_learned
