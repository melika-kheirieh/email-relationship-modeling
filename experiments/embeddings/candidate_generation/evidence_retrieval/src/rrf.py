"""Frozen Reciprocal Rank Fusion. Equal BM25 / embedding contribution."""

from __future__ import annotations

from typing import Mapping, Sequence

from .policy import RRF_K


def rrf_score(ranks: Sequence[int], *, k: int = RRF_K) -> float:
    return sum(1.0 / (k + rank) for rank in ranks)


def fuse_rankings(
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    *,
    k: int = RRF_K,
    weights: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse 1-based ranks. Missing documents contribute 0 from that list."""
    if weights is None:
        weights = {name: 1.0 for name in rankings}
    doc_ids: set[str] = set()
    rank_maps: dict[str, dict[str, int]] = {}
    for name, ranked in rankings.items():
        mapping: dict[str, int] = {}
        for index, (doc_id, _score) in enumerate(ranked, start=1):
            mapping[doc_id] = index
            doc_ids.add(doc_id)
        rank_maps[name] = mapping
    fused: list[tuple[str, float]] = []
    for doc_id in doc_ids:
        total = 0.0
        for name, mapping in rank_maps.items():
            rank = mapping.get(doc_id)
            if rank is None:
                continue
            total += weights.get(name, 1.0) * (1.0 / (k + rank))
        fused.append((doc_id, total))
    fused.sort(key=lambda item: (-item[1], item[0]))
    return fused
