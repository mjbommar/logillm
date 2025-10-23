from __future__ import annotations

import asyncio

import pytest

pytestmark = pytest.mark.unit

from logillm.core.modules import BaseModule
from logillm.core.types import Prediction


def test_base_module_default_forward_sync():
    m = BaseModule()
    res = m.call_sync(x=1)
    assert isinstance(res, Prediction)
    assert res.outputs.get("x") == 1


@pytest.mark.asyncio
async def test_module_tracing_and_caching():
    async def f(**kwargs):
        return Prediction(outputs=kwargs)

    m = BaseModule(forward_fn=f, config={"cache": True, "cache_size": 2})
    m.enable_tracing()
    out1 = await m(a=1)
    out2 = await m(a=1)  # should hit cache
    assert out1.outputs == out2.outputs
    trace = m.get_trace()
    assert trace is not None
    assert len(trace.steps) >= 1


@pytest.mark.asyncio
async def test_module_cache_ttl_expires():
    async def f(**kwargs):
        return Prediction(outputs={"t": time.time()})

    import time

    m = BaseModule(forward_fn=f, config={"cache": True, "cache_ttl_seconds": 0.01})
    a = await m()
    # Within TTL returns cached value
    b = await m()
    assert a.outputs["t"] == b.outputs["t"]
    # After TTL expires, new value
    await asyncio.sleep(0.02)
    c = await m()
    assert c.outputs["t"] != a.outputs["t"]
