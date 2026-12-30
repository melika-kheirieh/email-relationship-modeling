"""Deduplication metrics. Primary positives are DUPLICATE only. Rank inside the pool."""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Mapping, Sequence

from .policy import EVAL_CUTOFFS, MATERIAL_RANK_DELTA, NDCG_DUPLICATE_GAIN, PRIMARY_NDCG_K, SECONDARY_NDCG_K


def first_duplicate_rank(ranked_ids: Sequence[str], duplicates: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in duplicates:
            return index
    return None


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hit = set(ranked_ids[:k]).intersection(relevant)
    return len(hit) / len(relevant)


def mrr(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    rank = first_duplicate_rank(ranked_ids, relevant)
    if rank is None:
        return 0.0
    return 1.0 / rank


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    total = 0.0
    for index, gain in enumerate(gains[:k], start=1):
        total += gain / math.log2(index + 1)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    gains = [NDCG_DUPLICATE_GAIN if doc_id in relevant else 0.0 for doc_id in ranked_ids[:k]]
    ideal = sorted([NDCG_DUPLICATE_GAIN] * min(len(relevant), k), reverse=True)
    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg_at_k(gains, k) / ideal_dcg


def hard_negative_above_all_duplicates(
    ranked_ids: Sequence[str],
    duplicates: set[str],
    hard_negatives: set[str],
) -> bool:
    if not hard_negatives:
        return False
    first_dup = first_duplicate_rank(ranked_ids, duplicates)
    if first_dup is None:
        return any(doc_id in hard_negatives for doc_id in ranked_ids)
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in hard_negatives and index < first_dup:
            return True
    return False


def exact_duplicate_top1(ranked_ids: Sequence[str], duplicates: set[str]) -> bool | None:
    if len(duplicates) != 1:
        return None
    gold = next(iter(duplicates))
    return bool(ranked_ids) and ranked_ids[0] == gold


def pairwise_preference_accuracy(
    scores: Mapping[str, float],
    duplicates: set[str],
    distincts: set[str],
) -> float | None:
    """Family-level duplicate-vs-distinct pairwise preference. Ties count as 0.5."""
    pairs = 0
    hits = 0.0
    for dup_id in duplicates:
        if dup_id not in scores:
            continue
        for dist_id in distincts:
            if dist_id not in scores:
                continue
            pairs += 1
            dup_score = scores[dup_id]
            dist_score = scores[dist_id]
            if dup_score > dist_score:
                hits += 1.0
            elif dup_score == dist_score:
                hits += 0.5
    if pairs == 0:
        return None
    return hits / pairs


def query_metrics(
    ranked_ids: Sequence[str],
    scores: Mapping[str, float],
    duplicates: set[str],
    distincts: set[str],
    hard_negatives: set[str],
    *,
    pool_size: int,
    ambiguous: set[str] | None = None,
    dangerous: set[str] | None = None,
) -> dict[str, object]:
    first = first_duplicate_rank(ranked_ids, duplicates)
    ambiguous = ambiguous or set()
    dangerous = dangerous or set()
    first_ambiguous = first_duplicate_rank(ranked_ids, ambiguous)
    exact = exact_duplicate_top1(ranked_ids, duplicates)
    pairwise = pairwise_preference_accuracy(scores, duplicates, distincts)
    top1 = ranked_ids[0] if ranked_ids else None
    return {
        "recall_at_1": recall_at_k(ranked_ids, duplicates, 1),
        "recall_at_3": recall_at_k(ranked_ids, duplicates, 3),
        "recall_at_5": recall_at_k(ranked_ids, duplicates, 5),
        "mrr": mrr(ranked_ids, duplicates),
        "ndcg_at_3": ndcg_at_k(ranked_ids, duplicates, SECONDARY_NDCG_K),
        "ndcg_at_5": ndcg_at_k(ranked_ids, duplicates, PRIMARY_NDCG_K),
        "first_duplicate_rank": first,
        "first_duplicate_rank_or_unfound": first if first is not None else pool_size + 1,
        "found": first is not None,
        "exact_duplicate_top1": exact,
        "pairwise_preference_accuracy": pairwise,
        "duplicate_ids_at_1": [doc_id for doc_id in ranked_ids[:1] if doc_id in duplicates],
        "duplicate_ids_at_3": [doc_id for doc_id in ranked_ids[:3] if doc_id in duplicates],
        "duplicate_ids_at_5": [doc_id for doc_id in ranked_ids[:5] if doc_id in duplicates],
        "top_hard_negative": next((doc_id for doc_id in ranked_ids if doc_id in hard_negatives), None),
        "hard_negative_above_all_duplicates": hard_negative_above_all_duplicates(
            ranked_ids, duplicates, hard_negatives
        ),
        "first_ambiguous_rank": first_ambiguous,
        "top1": top1,
        "top1_score": scores.get(top1) if top1 is not None else None,
        "top3": list(ranked_ids[:3]),
        "top5": list(ranked_ids[:5]),
        "top1_is_dangerous": bool(top1 is not None and top1 in dangerous),
        "top3_dangerous_count": sum(1 for doc_id in ranked_ids[:3] if doc_id in dangerous),
        "pool_size": pool_size,
        "max_score": max(scores.values()) if scores else None,
        "cutoffs": list(EVAL_CUTOFFS),
    }


def mean(values: Iterable[float]) -> float:
    seq = list(values)
    return sum(seq) / len(seq) if seq else 0.0


def aggregate_match_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if not rows:
        return {}
    first_ranks = [int(row["first_duplicate_rank_or_unfound"]) for row in rows]
    found_ranks = [int(row["first_duplicate_rank"]) for row in rows if row["first_duplicate_rank"] is not None]
    exact_rows = [row for row in rows if row["exact_duplicate_top1"] is not None]
    pairwise_rows = [row for row in rows if row["pairwise_preference_accuracy"] is not None]
    return {
        "n_families": len(rows),
        "recall_at_1": mean(float(row["recall_at_1"]) for row in rows),
        "recall_at_3": mean(float(row["recall_at_3"]) for row in rows),
        "recall_at_5": mean(float(row["recall_at_5"]) for row in rows),
        "mrr": mean(float(row["mrr"]) for row in rows),
        "ndcg_at_3": mean(float(row["ndcg_at_3"]) for row in rows),
        "ndcg_at_5": mean(float(row["ndcg_at_5"]) for row in rows),
        "pairwise_preference_accuracy": (
            mean(float(row["pairwise_preference_accuracy"]) for row in pairwise_rows) if pairwise_rows else None
        ),
        "median_first_duplicate_rank": statistics.median(first_ranks),
        "mean_first_duplicate_rank": mean(float(x) for x in first_ranks),
        "median_first_duplicate_rank_found_only": statistics.median(found_ranks) if found_ranks else None,
        "n_unfound": sum(1 for row in rows if row["first_duplicate_rank"] is None),
        "hard_negative_above_all_duplicates_rate": mean(
            1.0 if row["hard_negative_above_all_duplicates"] else 0.0 for row in rows
        ),
        "exact_duplicate_top1_accuracy": (
            mean(1.0 if row["exact_duplicate_top1"] else 0.0 for row in exact_rows) if exact_rows else None
        ),
        "n_single_gold_families": len(exact_rows),
    }


def genuine_win(winner_first: int | None, loser_first: int | None) -> bool:
    if winner_first is None or winner_first > 3:
        return False
    if loser_first is None or loser_first > 3:
        return True
    return winner_first + MATERIAL_RANK_DELTA <= loser_first


def family_outcome(
    bm25_first: int | None,
    embedding_first: int | None,
    rrf_first: int | None,
) -> str:
    bm25_hit = bm25_first is not None and bm25_first <= 3
    emb_hit = embedding_first is not None and embedding_first <= 3
    rrf_hit = rrf_first is not None and rrf_first <= 3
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


def dangerous_top1_rate(rows: Sequence[Mapping[str, object]]) -> float:
    if not rows:
        return 0.0
    return mean(1.0 if row.get("top1_is_dangerous") else 0.0 for row in rows)
