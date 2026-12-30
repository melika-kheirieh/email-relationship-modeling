"""Deterministic candidate-pool membership. No embeddings, BM25, or gold labels."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .hashing import sha256_canonical
from .policy import POOL_MAX, POOL_MIN, POOL_RULE, POOL_RULE_ID


def dates_overlap_inclusive(event_date: str, t_min: str, t_max: str) -> bool:
    return t_min <= event_date <= t_max


def participant_overlap(event_ids: Sequence[str], query_ids: Sequence[str]) -> bool:
    return bool(set(event_ids) & set(query_ids))


def event_is_eligible(event: Mapping[str, Any], query: Mapping[str, Any]) -> bool:
    if event["organization_id"] != query["organization_id"]:
        return False
    if event["account_id"] != query["account_id"]:
        return False
    if not dates_overlap_inclusive(event["event_date"], query["t_min"], query["t_max"]):
        return False
    if not participant_overlap(event["participant_ids"], query["participant_ids"]):
        return False
    return True


def construct_pool(query: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> list[str]:
    pool = [row["event_id"] for row in events if event_is_eligible(row, query)]
    pool.sort()
    return pool


def construct_all_pools(
    queries: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for query in queries:
        event_ids = construct_pool(query, events)
        if not (POOL_MIN <= len(event_ids) <= POOL_MAX):
            raise ValueError(
                f"{query['query_id']} pool size {len(event_ids)} outside {POOL_MIN}-{POOL_MAX}"
            )
        rows.append(
            {
                "query_id": query["query_id"],
                "family_id": query["family_id"],
                "split": query["split"],
                "construction_rule_id": POOL_RULE_ID,
                "event_ids": event_ids,
                "pool_size": len(event_ids),
            }
        )
    return rows


def pool_rule_payload() -> dict[str, Any]:
    return dict(POOL_RULE)


def pool_rule_sha256() -> str:
    return sha256_canonical(pool_rule_payload())
