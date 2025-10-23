from __future__ import annotations

from logillm.optimizers.reflective.co_optimizer import ParetoFrontier


def test_pareto_frontier_respects_directions():
    pf = ParetoFrontier(keys=("acc", "latency"), directions={"acc": 1, "latency": -1})
    # First point: acc=0.8, latency=100ms
    pf.update("t1", {"acc": 0.8, "latency": 0.100})
    # Second point: acc=0.8, latency=120ms (worse latency => dominated)
    pf.update("t2", {"acc": 0.8, "latency": 0.120})
    # Third point: acc=0.82, latency=140ms (better accuracy but worse latency) => non-dominated
    pf.update("t3", {"acc": 0.82, "latency": 0.140})
    snap = pf.snapshot()
    ids = {p["trial"] for p in snap}
    assert "t1" in ids and "t3" in ids and "t2" not in ids

