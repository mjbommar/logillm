
from logillm.optimizers.search.grid import generate_grid, propose_grid_hyperparameters


def test_generate_grid_basic():
    space = {"temperature": [0.1, 0.5], "top_p": [0.8, 0.9]}
    combos = generate_grid(space)
    assert len(combos) == 4
    assert {"temperature", "top_p"} <= set(combos[0].keys())


def test_propose_grid_hyperparameters_mutations():
    prop = propose_grid_hyperparameters(
        target="MySignature",
        from_params={"max_tokens": 128},
        space={"temperature": [0.1, 0.2]},
    )
    assert len(prop.mutations) == 2
    ids = [m.change_id for m in prop.mutations]
    # Expect stable, readable IDs
    assert all(id.startswith("grid_temperature=") for id in ids)
    assert all("max_tokens" not in id for id in ids)  # base params not encoded, only changed ones
