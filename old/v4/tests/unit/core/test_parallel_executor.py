import asyncio

import pytest

from logillm.core.parallel import Parallel


@pytest.mark.asyncio
async def test_parallel_runs_multiple_pairs():
    par = Parallel(concurrency=2)

    async def echo(delay: float, x: str) -> str:
        await asyncio.sleep(delay)
        return x

    pairs = [
        (echo, (0.05, "a")),
        (echo, (0.01, "b")),
        (echo, (0.02, "c")),
    ]
    results = await par.run(pairs)
    assert results == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_parallel_collects_failures_when_enabled():
    par = Parallel(concurrency=2, return_failed_examples=True)

    def will_fail(x: int) -> int:
        if x == 2:
            raise ValueError("boom")
        return x

    pairs = [
        (will_fail, (1,)),
        (will_fail, (2,)),
        (will_fail, (3,)),
    ]
    results, failed, exceptions = await par.run(pairs)
    assert results[0] == 1
    assert results[2] == 3
    assert len(failed) == 1
    assert isinstance(exceptions[0], Exception)
