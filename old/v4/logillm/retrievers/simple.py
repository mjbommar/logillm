from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _tokenize(text: str) -> list[str]:
    s = (text or "").lower()
    buf = []
    cur = []
    for ch in s:
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                buf.append("".join(cur))
                cur = []
    if cur:
        buf.append("".join(cur))
    return buf


def _tf(vec: dict[str, int]) -> dict[str, float]:
    total = sum(vec.values()) or 1
    return {k: v / total for k, v in vec.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    # dot(a,b) / (||a|| * ||b||)
    dot = 0.0
    for k, av in a.items():
        bv = b.get(k)
        if bv:
            dot += av * bv
    norm_a = sum(v * v for v in a.values()) ** 0.5 or 1.0
    norm_b = sum(v * v for v in b.values()) ** 0.5 or 1.0
    return dot / (norm_a * norm_b)


@dataclass
class RetrievalResult:
    doc_id: str
    score: float
    text: str
    meta: dict[str, Any]


class SimpleRetriever:
    """A dependency-free lexical retriever using cosine similarity over term frequency.

    Corpus items are dicts with keys: 'id' (str) and 'text' (str). Any extra keys are preserved in meta.
    """

    def __init__(self, corpus: list[dict[str, Any]]):
        self._docs: list[dict[str, Any]] = []
        self._vecs: list[dict[str, float]] = []
        for item in corpus:
            did = str(item.get("id")) if item.get("id") is not None else str(len(self._docs))
            text = str(item.get("text") or "")
            toks = _tokenize(text)
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self._docs.append(
                {
                    "id": did,
                    "text": text,
                    **{k: v for k, v in item.items() if k not in ("id", "text")},
                }
            )
            self._vecs.append(_tf(counts))

    def search(self, query: str, k: int = 5) -> list[RetrievalResult]:
        q_toks = _tokenize(query)
        q_counts: dict[str, int] = {}
        for t in q_toks:
            q_counts[t] = q_counts.get(t, 0) + 1
        q_vec = _tf(q_counts)
        scored: list[tuple[float, int]] = []
        for i, dv in enumerate(self._vecs):
            s = _cosine(q_vec, dv)
            scored.append((s, i))
        scored.sort(key=lambda x: x[0], reverse=True)
        out: list[RetrievalResult] = []
        for s, i in scored[: max(0, int(k))]:
            d = self._docs[i]
            out.append(
                RetrievalResult(
                    doc_id=d["id"],
                    score=s,
                    text=d["text"],
                    meta={k: v for k, v in d.items() if k not in ("id", "text")},
                )
            )
        return out


__all__ = ["SimpleRetriever", "RetrievalResult"]
