from logillm.optimizers.search import GridSearch, RandomSearch


def test_grid_search_enumeration():
    space = {"a": [1, 2], "b": ["x", "y"]}
    gs = GridSearch(space)
    s1 = gs.suggest(1)
    s2 = gs.suggest(2)
    s3 = gs.suggest(5)
    all_params = [*s1, *s2, *s3]
    assert len(all_params) == 4
    combos = {(p["a"], p["b"]) for p in all_params}
    assert combos == {(1, "x"), (1, "y"), (2, "x"), (2, "y")}


def test_random_search_deterministic_seed():
    space = {"x": (0.0, 1.0), "k": ["a", "b", "c"], "n": (1, 3, int)}
    r1 = RandomSearch(space, seed=123)
    r2 = RandomSearch(space, seed=123)
    params1 = r1.suggest(5)
    params2 = r2.suggest(5)
    assert params1 == params2
