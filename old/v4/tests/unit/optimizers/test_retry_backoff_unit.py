import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.exceptions.provider import RateLimitError
from logillm.optimizers.evaluate import dataset as _eval_mod
from logillm.optimizers.observability import OptimizationJSONLWriter


class _Sig(Signature):
    text: str = Input(description="text")
    category: str = Output(description="category")


class _FakeProvider:
    provider_type = type("PT", (), {"value": "mock"})()
    model = "mock"

    def __init__(self):
        self.calls = 0

    async def predict(
        self, signature, inputs, adapter_format, system_prompt, use_cache, generation_params
    ):
        self.calls += 1
        if self.calls == 1:
            raise RateLimitError("rate limit", retry_after=0.01, provider="mock", model="mock")

        # Minimal fake prediction matching adapters that expect dict outputs
        class _Pred:
            outputs = {"category": "billing"}
            usage = type(
                "U",
                (),
                {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "prompt_cost": 0.0,
                    "completion_cost": 0.0,
                    "total_cost": 0.0,
                },
            )()
            metadata = {"output_mode": "prompted", "mode_reason": None, "limit_clamps": {}}

        return _Pred()


@pytest.mark.asyncio
async def test_retry_backoff_on_ratelimit(tmp_path):
    provider = _FakeProvider()
    writer = OptimizationJSONLWriter(str(tmp_path / "optim.jsonl"))
    dataset = [{"text": "Payment failed", "category": "billing"}]
    score, details = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id="run_retry",
        trial_id="trial_retry",
        provider=provider,
        signature=_Sig,
        dataset=dataset,
        adapter_format=AdapterFormat.JSON,
        metric="accuracy",
        instructions="Classify",
        generation_params={"_retries": 1, "_backoff_initial": 0.001},
        use_cache=True,
    )
    assert provider.calls >= 2
    assert isinstance(score, float)
