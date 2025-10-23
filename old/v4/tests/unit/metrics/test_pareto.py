from logillm.optimizers.metrics.pareto import ParetoFrontier


def test_pareto_frontier_update_and_snapshot():
    pf = ParetoFrontier(keys=["acc", "cost"], directions={"acc": 1, "cost": -1})

    pf.update("a", {"acc": 0.7, "cost": 1.0})
    pf.update("b", {"acc": 0.8, "cost": 1.2})  # worse cost, better acc -> non-dominated together
    pf.update("c", {"acc": 0.6, "cost": 1.5})  # dominated by a and b -> should be discarded
    pf.update("d", {"acc": 0.75, "cost": 0.9})  # dominates a

    snap = pf.snapshot()
    ids = {p["trial"] for p in snap}
    # 'a' is dominated by 'd', 'c' dominated by others
    assert "a" not in ids
    assert "c" not in ids
    assert "b" in ids
    assert "d" in ids
