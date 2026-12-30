"""Retrieval metrics. Primary positives are RELEVANT only."""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Mapping, Sequence

from .policy import (
    EVAL_CUTOFFS,
    MATERIAL_RANK_DELTA,
    NDCG_RELEVANT_GAIN,
    PRIMARY_NDCG_K,
)


def first_relevant_rank(ranked_ids: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return index
    return None


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hit = set(ranked_ids[:k]).intersection(relevant)
    return len(hit) / len(relevant)


def mrr(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    rank = first_relevant_rank(ranked_ids, relevant)
    if rank is None:
        return 0.0
    return 1.0 / rank


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    total = 0.0
    for index, gain in enumerate(gains[:k], start=1):
        total += gain / math.log2(index + 1)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    gains = [NDCG_RELEVANT_GAIN if doc_id in relevant else 0.0 for doc_id in ranked_ids[:k]]
    ideal = sorted([NDCG_RELEVANT_GAIN] * min(len(relevant), k), reverse=True)
    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg_at_k(gains, k) / ideal_dcg


def hard_negative_above_all_relevant(
    ranked_ids: Sequence[str],
    relevant: set[str],
    hard_negatives: set[str],
) -> bool:
    if not relevant or not hard_negatives:
        return False
    last_relevant = None
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            last_relevant = index
    if last_relevant is None:
        return True
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in hard_negatives and index < last_relevant:
            # above ALL relevant means the hard negative is better than every relevant
            first_rel = first_relevant_rank(ranked_ids, relevant)
            return first_rel is None or index < first_rel
    return False


def hard_negative_above_all_relevant_strict(
    ranked_ids: Sequence[str],
    relevant: set[str],
    hard_negatives: set[str],
) -> bool:
    """True iff at least one hard negative is ranked above every RELEVANT item."""
    if not hard_negatives:
        return False
    first_rel = first_relevant_rank(ranked_ids, relevant)
    if first_rel is None:
        return any(doc_id in hard_negatives for doc_id in ranked_ids)
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in hard_negatives and index < first_rel:
            return True
    return False


def query_metrics(
    ranked_ids: Sequence[str],
    relevant: set[str],
    hard_negatives: set[str],
    *,
    corpus_size: int,
    ambiguous: set[str] | None = None,
) -> dict[str, object]:
    first = first_relevant_rank(ranked_ids, relevant)
    ambiguous = ambiguous or set()
    first_ambiguous = first_relevant_rank(ranked_ids, ambiguous)
    return {
        "recall_at_1": recall_at_k(ranked_ids, relevant, 1),
        "recall_at_3": recall_at_k(ranked_ids, relevant, 3),
        "recall_at_5": recall_at_k(ranked_ids, relevant, 5),
        "mrr": mrr(ranked_ids, relevant),
        "ndcg_at_5": ndcg_at_k(ranked_ids, relevant, PRIMARY_NDCG_K),
        "first_relevant_rank": first,
        "first_relevant_rank_or_unfound": first if first is not None else corpus_size + 1,
        "found": first is not None,
        "relevant_ids_at_3": [doc_id for doc_id in ranked_ids[:3] if doc_id in relevant],
        "relevant_ids_at_5": [doc_id for doc_id in ranked_ids[:5] if doc_id in relevant],
        "top_hard_negative": next((doc_id for doc_id in ranked_ids if doc_id in hard_negatives), None),
        "hard_negative_above_all_relevant": hard_negative_above_all_relevant_strict(
            ranked_ids, relevant, hard_negatives
        ),
        "first_ambiguous_rank": first_ambiguous,
        "ambiguous_ids_at_5": [doc_id for doc_id in ranked_ids[:5] if doc_id in ambiguous],
        "top1": ranked_ids[0] if ranked_ids else None,
        "top3": list(ranked_ids[:3]),
        "top5": list(ranked_ids[:5]),
    }


def mean(values: Iterable[float]) -> float:
    seq = list(values)
    return sum(seq) / len(seq) if seq else 0.0


def aggregate_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if not rows:
        return {}
    first_ranks = [int(row["first_relevant_rank_or_unfound"]) for row in rows]
    found_ranks = [int(row["first_relevant_rank"]) for row in rows if row["first_relevant_rank"] is not None]
    return {
        "n_queries": len(rows),
        "recall_at_1": mean(float(row["recall_at_1"]) for row in rows),
        "recall_at_3": mean(float(row["recall_at_3"]) for row in rows),
        "recall_at_5": mean(float(row["recall_at_5"]) for row in rows),
        "mrr": mean(float(row["mrr"]) for row in rows),
        "ndcg_at_5": mean(float(row["ndcg_at_5"]) for row in rows),
        "median_first_relevant_rank": statistics.median(first_ranks),
        "mean_first_relevant_rank": mean(float(x) for x in first_ranks),
        "median_first_relevant_rank_found_only": statistics.median(found_ranks) if found_ranks else None,
        "n_unfound": sum(1 for row in rows if row["first_relevant_rank"] is None),
        "hard_negative_above_all_relevant_rate": mean(
            1.0 if row["hard_negative_above_all_relevant"] else 0.0 for row in rows
        ),
    }


def genuine_win(winner_first: int | None, loser_first: int | None) -> bool:
    if winner_first is None or winner_first > 5:
        return False
    if loser_first is None or loser_first > 5:
        return True
    return winner_first + MATERIAL_RANK_DELTA <= loser_first


def family_outcome(
    bm25_first: int | None,
    embedding_first: int | None,
    rrf_first: int | None,
) -> str:
    bm25_hit = bm25_first is not None and bm25_first <= 5
    emb_hit = embedding_first is not None and embedding_first <= 5
    rrf_hit = rrf_first is not None and rrf_first <= 5
    if not bm25_hit and not emb_hit and not rrf_hit:
        return "ALL_FAIL"
    emb_over_bm25 = genuine_win(embedding_first, bm25_first)
    bm25_over_emb = genuine_win(bm25_first, embedding_first)
    rrf_over_bm25 = genuine_win(rrf_first, bm25_first)
    rrf_over_emb = genuine_win(rrf_first, embedding_first)
    if rrf_over_bm25 and rrf_over_emb:
        return "HYBRID_WIN"
    if emb_over_bm25:
        return "EMBEDDING_WIN"
    if bm25_over_emb:
        return "LEXICAL_WIN"
    return "TIE"
