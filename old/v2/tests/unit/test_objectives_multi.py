from logillm.optimizers.metrics import F1, ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import MultiObjective, Objective


def test_multiobjective_lexicographic():
    # Prepare per-item results as if computed by evaluator
    items = [
        {"ExactMatch": 1.0, "F1": 0.8},
        {"ExactMatch": 1.0, "F1": 0.6},
        {"ExactMatch": 0.0, "F1": 0.9},
    ]
    obj1 = Objective(metrics=[MetricSpec("ExactMatch", MetricDirection.MAXIMIZE, ExactMatch(), mean)])
    obj2 = Objective(metrics=[MetricSpec("F1", MetricDirection.MAXIMIZE, F1(), mean)])
    mo = MultiObjective(objectives=[obj1, obj2])
    fitness, metrics, cons = mo.score(items)
    # Fitness should be dominated by ExactMatch average = 2/3
    assert 0.66 <= fitness <= 0.67
    assert metrics["obj0.ExactMatch"] == (2 / 3)

