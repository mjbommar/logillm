from logillm.optimizers.metrics.reliability import bootstrap_mean, repeated_mean


def test_bootstrap_and_repeated_mean():
    vals = [0.0, 1.0, 1.0, 0.0]
    bmean = bootstrap_mean(vals, samples=50, seed=123)
    assert 0.3 <= bmean <= 0.7
    rmean = repeated_mean(vals, repeats=10)
    assert rmean == sum(vals) / len(vals)

