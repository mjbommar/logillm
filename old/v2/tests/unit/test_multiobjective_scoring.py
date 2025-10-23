from __future__ import annotations

from logillm.optimizers.metrics import ExactMatch, F1, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import MultiObjective, Objective


def test_multiobjective_lexicographic_behavior():
    # First objective (ExactMatch) dominates fitness; second objective (F1) is for reporting
    obj1 = Objective(metrics=[MetricSpec("em", MetricDirection.MAXIMIZE, ExactMatch(), mean)])
    obj2 = Objective(metrics=[MetricSpec("f1", MetricDirection.MAXIMIZE, F1(), mean)])
    mo = MultiObjective(objectives=[obj1, obj2])

    # Two examples: 1) exact match true, 2) off by token
    items = [
        {"em": 1.0, "f1": 1.0},
        {"em": 0.0, "f1": 0.5},
    ]

    fitness, metrics, constraints = mo.score(items)

    # Fitness equals the first objective's fitness: mean(em)
    assert fitness == (1.0 + 0.0) / 2
    # Prefixed metrics reported for both objectives
    assert "obj0.em" in metrics and "obj1.f1" in metrics
    # No constraints set
    assert constraints == {}

