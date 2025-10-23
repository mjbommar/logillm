
from logillm.optimizers.metrics.scorers import compute_metric


def test_compute_metric_accuracy_default():
    gold = ["a", "b", "c", None]
    preds = ["a", "x", "c", "ignored"]
    res = compute_metric("accuracy", gold, preds)
    assert "accuracy" in res and abs(res["accuracy"] - (2 / 3)) < 1e-6


def test_compute_metric_precision_recall_f1_macro():
    gold = ["a", "a", "b", "b"]
    preds = ["a", "b", "b", "b"]

    # Macro averages
    p = compute_metric("precision_macro", gold, preds)["precision_macro"]
    r = compute_metric("recall_macro", gold, preds)["recall_macro"]
    f1 = compute_metric("f1_macro", gold, preds)["f1_macro"]

    assert 0.0 <= p <= 1.0
    assert 0.0 <= r <= 1.0
    assert 0.0 <= f1 <= 1.0

    # Generic names map to macro
    f1_generic = compute_metric("f1", gold, preds)["f1_macro"]
    assert abs(f1_generic - f1) < 1e-9


def test_compute_metric_precision_recall_f1_micro():
    gold = ["a", "a", "b", "b"]
    preds = ["a", "b", "b", "b"]
    p = compute_metric("precision_micro", gold, preds)["precision_micro"]
    r = compute_metric("recall_micro", gold, preds)["recall_micro"]
    f1 = compute_metric("f1_micro", gold, preds)["f1_micro"]
    assert 0.0 <= p <= 1.0
    assert 0.0 <= r <= 1.0
    assert 0.0 <= f1 <= 1.0
