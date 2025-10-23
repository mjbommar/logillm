from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any


def compute_accuracy(gold: Sequence[Any], preds: Sequence[Any]) -> float:
    n = 0
    c = 0
    for g, p in zip(gold, preds):
        if g is None:
            continue
        n += 1
        c += 1 if p == g else 0
    return (c / n) if n else 0.0


def compute_metric(name: str, gold: Sequence[Any], preds: Sequence[Any]) -> dict[str, float]:
    """Compute a named metric or return a safe default.

    Supported names:
    - accuracy | acc
    - precision_macro | recall_macro | f1_macro
    - precision_micro | recall_micro | f1_micro
    - precision | recall | f1 (defaults to macro averages)

    Falls back to {name: accuracy} if unknown, to keep pipelines robust.
    """
    name = (name or "").lower()
    if name in ("acc", "accuracy"):
        acc = compute_accuracy(gold, preds)
        return {"accuracy": acc}
    if name in ("precision", "recall", "f1", "precision_macro", "recall_macro", "f1_macro"):
        res = compute_precision_recall_f1(gold, preds, average="macro")
        # Map generic names to macro keys
        key_map = {
            "precision": "precision_macro",
            "recall": "recall_macro",
            "f1": "f1_macro",
        }
        metric_key = key_map.get(name, name)
        return {metric_key: res.get(metric_key, 0.0)}
    if name in ("precision_micro", "recall_micro", "f1_micro"):
        res = compute_precision_recall_f1(gold, preds, average="micro")
        return {name: res.get(name, 0.0)}
    # Default: accuracy as a safe baseline
    acc = compute_accuracy(gold, preds)
    return {name: acc}


def compute_precision_recall_f1(
    gold: Sequence[Any], preds: Sequence[Any], *, average: str = "macro"
) -> dict[str, float]:
    """Compute precision, recall, and F1 for classification.

    Supports 'macro' (unweighted mean over classes) and 'micro' (global).
    """
    # Build counts
    labels = sorted(set([g for g in gold if g is not None] + [p for p in preds if p is not None]))
    tp = Counter(dict.fromkeys(labels, 0))
    fp = Counter(dict.fromkeys(labels, 0))
    fn = Counter(dict.fromkeys(labels, 0))

    for g, p in zip(gold, preds):
        if g is None or p is None:
            continue
        if p == g:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1

    def safe_div(x: float, y: float) -> float:
        return (x / y) if y else 0.0

    if average == "micro":
        tp_sum = sum(tp.values())
        fp_sum = sum(fp.values())
        fn_sum = sum(fn.values())
        precision = safe_div(tp_sum, (tp_sum + fp_sum))
        recall = safe_div(tp_sum, (tp_sum + fn_sum))
        f1 = safe_div(2 * precision * recall, (precision + recall)) if (precision + recall) else 0.0
        return {"precision_micro": precision, "recall_micro": recall, "f1_micro": f1}

    # macro
    precisions = []
    recalls = []
    f1s = []
    for l in labels:
        p = safe_div(tp[l], (tp[l] + fp[l]))
        r = safe_div(tp[l], (tp[l] + fn[l]))
        f1 = safe_div(2 * p * r, (p + r)) if (p + r) else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    precision = sum(precisions) / len(precisions) if precisions else 0.0
    recall = sum(recalls) / len(recalls) if recalls else 0.0
    f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return {"precision_macro": precision, "recall_macro": recall, "f1_macro": f1}


def jaccard_tokens(a: str, b: str, *, lowercase: bool = True, head_n: int | None = None) -> float:
    """Compute Jaccard similarity over token sets with simple normalization.

    - lowercase: normalize tokens to lowercase
    - head_n: if provided, keep only the first N characters of each token (simple stemming)
    """
    import re

    def norm(text: str) -> set[str]:
        if lowercase:
            text = text.lower()
        # Split on non-word characters
        toks = [t for t in re.split(r"\W+", text) if t]
        if head_n is not None and head_n > 0:
            toks = [t[:head_n] for t in toks]
        return set(toks)

    sa, sb = norm(a or ""), norm(b or "")
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


__all__ = ["compute_metric", "compute_accuracy"]
