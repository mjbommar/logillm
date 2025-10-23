from logillm.optimizers.base import ReliabilityMode
from logillm.optimizers.metrics import MetricDirection, MetricSpec
from logillm.optimizers.metrics.aggregators import mean
from logillm.optimizers.objectives import Objective


def test_objective_bootstrap_reliability():
    items = [{"ExactMatch": v} for v in [1.0, 1.0, 0.0, 0.0]]
    spec = MetricSpec(
        name="ExactMatch",
        direction=MetricDirection.MAXIMIZE,
        scorer=lambda **kwargs: 0.0,  # not used here
        aggregator=mean,
        reliability=ReliabilityMode.BOOTSTRAP,
        bootstrap_samples=50,
    )
    obj = Objective(metrics=[spec])
    fitness, metrics, _ = obj.score(items)
    # Roughly near 0.5, allow a wide band
    assert 0.3 <= metrics["ExactMatch"] <= 0.7

