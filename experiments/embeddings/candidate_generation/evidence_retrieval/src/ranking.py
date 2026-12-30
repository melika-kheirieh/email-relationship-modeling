"""Cosine ranking over L2-normalized vectors. Standard library only."""

from __future__ import annotations

import math
from typing import Sequence


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def l2_norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = l2_norm(a)
    nb = l2_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def rank_by_cosine(
    query_vector: Sequence[float],
    corpus: Sequence[tuple[str, Sequence[float]]],
) -> list[tuple[str, float]]:
    scored = [(doc_id, cosine(query_vector, vector)) for doc_id, vector in corpus]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored
