from logillm.optimizers.search.random import propose_random_hyperparameters, sample_random


def test_sample_random_mixed_space_deterministic():
    space = {
        "temperature": (0.0, 1.0),
        "top_p": [0.8, 0.9, 1.0],
    }
    s1 = sample_random(space, n=5, seed=42)
    s2 = sample_random(space, n=5, seed=42)
    assert s1 == s2
    assert len(s1) == 5
    assert all(0.0 <= x["temperature"] <= 1.0 for x in s1)


def test_propose_random_hyperparameters_mutations():
    space = {"temperature": (0.0, 1.0)}
    prop = propose_random_hyperparameters(target="Sig", from_params=None, space=space, n=3, seed=1)
    assert len(prop.mutations) == 3
    for m in prop.mutations:
        assert m.type == "hyperparameters"
        assert m.target == "Sig"
        assert "temperature" in (m.to_value or {})
