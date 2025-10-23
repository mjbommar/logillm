from logillm.optimizers.base import Budget
from logillm.optimizers.budget import BudgetController


def test_budget_controller_stops_on_trials_and_patience():
    bc = BudgetController(Budget(max_trials=3, patience=2))
    assert not bc.should_stop()
    bc.update(fitness=0.1)
    assert not bc.should_stop()
    bc.update(fitness=0.1)
    assert not bc.should_stop()
    bc.update(fitness=0.0)
    # Now trials == 3 triggers stop
    assert bc.should_stop()

