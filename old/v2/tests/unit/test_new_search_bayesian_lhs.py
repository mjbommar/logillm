from logillm.optimizers.search import LatinHypercubeSearch, SimpleBayesianSearch


def test_lhs_determinism_and_bounds():
    space = {"x": (0.0, 1.0), "n": (1, 5, int), "k": ["a", "b", "c"]}
    lhs1 = LatinHypercubeSearch(space, n_samples=10, seed=42)
    lhs2 = LatinHypercubeSearch(space, n_samples=10, seed=42)

    p1 = lhs1.suggest(10)
    p2 = lhs2.suggest(10)
    assert p1 == p2  # deterministic with same seed

    for cfg in p1:
        assert 0.0 <= cfg["x"] <= 1.0
        assert 1 <= cfg["n"] <= 5
        assert cfg["k"] in {"a", "b", "c"}


def test_simple_bayesian_converges_on_quadratic():
    # One-dimensional smooth objective with optimum at x=0.7
    space = {"x": (0.0, 1.0)}
    bo = SimpleBayesianSearch(
        space,
        n_warmup=5,
        n_candidates=100,
        exploration_weight=0.05,
        kernel_bandwidth=0.1,
        seed=123,
        acquisition="ucb",
    )

    def score_fn(x: float) -> float:
        return -((x - 0.7) ** 2)

    for _ in range(30):
        cfg = bo.suggest(1)[0]
        s = score_fn(float(cfg["x"]))
        bo.update(cfg, s)

    assert bo.best_config is not None
    best_x = float(bo.best_config["x"])  # type: ignore[assignment]
    assert abs(best_x - 0.7) < 0.15

