
import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.optimizers.replay import replay_from_recipe


class _Sig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


@pytest.mark.asyncio
async def test_replay_from_recipe_with_fake_eval(tmp_path, monkeypatch: pytest.MonkeyPatch):
    # Monkeypatch evaluator to avoid network
    import logillm.optimizers.evaluate.dataset as eval_mod

    async def fake_eval(**kwargs):
        metric = kwargs.get("metric", "accuracy")
        return 0.77, {"metrics": {metric: 0.77}}

    monkeypatch.setattr(eval_mod, "evaluate_dataset", fake_eval, raising=False)

    recipe = {
        "provider": "google",
        "model": "gemini-2.5-flash",
        "signature": "_Sig",
        "adapter": "json",
        "dataset_hash": "x",
        "generation_params": {"temperature": 0.2},
    }

    score, details = await replay_from_recipe(
        recipe=recipe,
        signature=_Sig,
        dataset=[{"text": "a", "category": "x"}],
        instructions="Label",
        jsonl_path=str(tmp_path / "replay.jsonl"),
    )

    assert score == pytest.approx(0.77, rel=1e-6)
    content = (tmp_path / "replay.jsonl").read_text()
    assert "optimization_run_start" in content
    assert "trial_start" in content
    assert "optimization_run_end" in content
