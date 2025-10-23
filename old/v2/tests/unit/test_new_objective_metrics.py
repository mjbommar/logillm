import math

from logillm.optimizers.metrics import ExactMatch, MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean, median, quantile, trimmed_mean
from logillm.optimizers.objectives import Objective, gte


def test_metric_aggregators_basic():
    values = [0, 1, 2, 3, 4]
    assert mean(values) == 2
    assert median(values) == 2
    assert math.isclose(trimmed_mean(values, p=0.2), 2.0)
    assert quantile(values, q=0.0) == 0
    assert quantile(values, q=1.0) == 4


def test_objective_exact_match_and_constraints():
    spec = MetricSpec(
        name="ExactMatch",
        direction=MetricDirection.MAXIMIZE,
        scorer=ExactMatch(),
        aggregator=mean,
    )
    obj = Objective(metrics=[spec], weights={"ExactMatch": 1.0}, constraints=[gte("ExactMatch", 0.5)])
    items = [
        {"ExactMatch": 1.0},
        {"ExactMatch": 0.0},
        {"ExactMatch": 1.0},
        {"ExactMatch": 0.0},
    ]
    fitness, metrics, cons = obj.score(items)
    assert metrics["ExactMatch"] == 0.5
    assert fitness == 0.5
    assert list(cons.values()) == [True]

