from __future__ import annotations

import pytest

from logillm.core.predict import Predict
from logillm.core.refine import Refine
from logillm.core.retry import Retry, RetryStrategy
from logillm.core.signatures import parse_signature_string
from logillm.providers.mock import MockProvider
from tests.fixtures.mock_components import FlakyModule


@pytest.mark.asyncio
async def test_retry_wraps_module_and_retries():
    # Module that fails first time then succeeds
    mod = FlakyModule(fail_times=1, signature=parse_signature_string("text -> output"))
    wrapper = Retry(mod, max_retries=2, strategy=RetryStrategy.IMMEDIATE)
    out = await wrapper(text="hello")
    assert out.success is True
    # Retry may append feedback to the text field; ensure base content present
    assert "hello" in str(out.outputs.get("output", ""))


@pytest.mark.asyncio
async def test_refine_runs_multiple_attempts_and_returns_best():
    # Predict with mock provider returns short answer; reward prefers shorter
    sig = parse_signature_string("question -> answer")
    provider = MockProvider(response_text="answer: short")
    p = Predict(signature=sig, provider=provider)

    def reward(_inputs, pred):
        ans = pred.outputs.get("answer", "")
        return max(0.0, 1.0 - (len(str(ans).split()) - 1) * 0.3)

    ref = Refine(p, N=2, reward_fn=reward, threshold=0.1)
    out = await ref(question="Q")
    assert out.success is True
    assert "refinement_attempts" in out.metadata
