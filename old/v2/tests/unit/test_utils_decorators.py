from __future__ import annotations

import asyncio
import time
import warnings

import pytest

pytestmark = pytest.mark.unit

from logillm.utils import decorators as d


def test_cached_and_cache_controls():
    calls = {"n": 0}

    @d.cached(ttl=60)
    def compute(x):
        calls["n"] += 1
        return x * 2

    # First call computes
    assert compute(3) == 6
    # Second call hits cache
    assert compute(3) == 6
    assert calls["n"] == 1
    # Inspect and clear cache
    info = compute.cache_info()
    assert info["size"] == 1
    compute.cache_clear()
    assert compute.cache_info()["size"] == 0


@pytest.mark.asyncio
async def test_async_cached():
    calls = {"n": 0}

    @d.async_cached(ttl=60)
    async def compute(x):
        calls["n"] += 1
        await asyncio.sleep(0)
        return x + 1

    assert await compute(1) == 2
    # Cached
    assert await compute(1) == 2
    assert calls["n"] == 1


def test_traced_and_timed_and_validated_and_deprecated(capsys):
    @d.traced()
    @d.timed(log_func=lambda msg: None)
    @d.validated(input_schema={"type": "object"}, output_schema={"type": "number"}, strict=False)
    def add(a, b):
        return a + b

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        @d.deprecated(message="old func", version="0.1")
        def old():
            return "ok"

        assert old() == "ok"
        assert any("old func" in str(item.message) for item in w)

    assert add(2, 3) == 5
    # traces present
    assert hasattr(add, "get_traces")
    assert add.trace_count() >= 1
    add.clear_traces()
    assert add.trace_count() == 0


def test_retry_and_rate_limited():
    attempts = {"n": 0}

    @d.retry(max_attempts=3, delay=0.001, backoff=1.0, exceptions=(ValueError,))
    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ValueError("try again")
        return "done"

    t0 = time.time()
    assert flaky() == "done"
    assert attempts["n"] == 3
    assert time.time() - t0 >= 0.002

    # Rate limiting: allow 2 calls per 0.01s, then sleep
    calls = []

    @d.rate_limited(calls=2, period=0.01)
    def record(x):
        calls.append(x)

    record(1)
    record(2)
    record(3)  # may sleep briefly
    assert calls == [1, 2, 3]


@pytest.mark.asyncio
async def test_async_retry_and_synchronized():
    attempts = {"n": 0}

    @d.async_retry(max_attempts=2, delay=0.001, backoff=1.0, exceptions=(ValueError,))
    async def flaky_async():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise ValueError("fail once")
        await asyncio.sleep(0)
        return "ok"

    assert await flaky_async() == "ok"

    # synchronized
    shared = {"n": 0}

    @d.synchronized()
    async def inc():
        tmp = shared["n"]
        await asyncio.sleep(0)
        shared["n"] = tmp + 1

    await asyncio.gather(*(inc() for _ in range(5)))
    assert shared["n"] == 5
