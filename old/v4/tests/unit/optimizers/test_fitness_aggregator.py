from logillm.optimizers.metrics.fitness import compute_fitness_from_metrics
from logillm.optimizers.metrics.spec import FitnessSpec, MetricSpec


def test_fitness_weighted_sum_and_maximize_flags():
    metrics = {"accuracy": 0.8, "latency_norm": 0.2}
    spec = FitnessSpec(
        metrics=[
            MetricSpec(name="accuracy", weight=0.8, maximize=True),
            MetricSpec(name="latency_norm", weight=0.2, maximize=False),
        ],
        hard_fail_on_threshold=False,
    )
    fitness, comps = compute_fitness_from_metrics(metrics, spec)
    # Expected: 0.8*0.8 + 0.2*(1-0.2) = 0.64 + 0.16 = 0.80
    assert abs(fitness - 0.80) < 1e-6
    assert any(c["name"] == "accuracy" for c in comps)


def test_fitness_threshold_hard_fail():
    metrics = {"accuracy": 0.5}
    spec = FitnessSpec(
        metrics=[MetricSpec(name="accuracy", weight=1.0, maximize=True, threshold=0.6)],
        hard_fail_on_threshold=True,
    )
    fitness, comps = compute_fitness_from_metrics(metrics, spec)
    assert fitness == 0.0
    assert any(c.get("hard_fail") for c in comps)
