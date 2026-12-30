"""Deterministic candidate-pool membership. No embeddings, BM25, or gold labels."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .hashing import sha256_canonical
from .policy import POOL_MAX, POOL_MIN, POOL_RULE, POOL_RULE_ID


def dates_overlap_inclusive(event_date: str, t_min: str, t_max: str) -> bool:
    return t_min <= event_date <= t_max


def identity_overlap(record: Mapping[str, Any], query: Mapping[str, Any]) -> bool:
    record_ids = set(record.get("entity_ids") or []) | set(record.get("participant_ids") or [])
    query_ids = set(query.get("entity_ids") or []) | set(query.get("participant_ids") or [])
    return bool(record_ids & query_ids)


def record_is_eligible(record: Mapping[str, Any], query: Mapping[str, Any]) -> bool:
    incoming_id = query.get("incoming_record_id")
    if incoming_id and record["record_id"] == incoming_id:
        return False
    if record["organization_id"] != query["organization_id"]:
        return False
    if record["account_id"] != query["account_id"]:
        return False
    if not dates_overlap_inclusive(record["event_date"], query["t_min"], query["t_max"]):
        return False
    if not identity_overlap(record, query):
        return False
    return True


def construct_pool(query: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> list[str]:
    pool = [row["record_id"] for row in records if record_is_eligible(row, query)]
    pool.sort()
    return pool


def construct_all_pools(
    queries: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for query in queries:
        record_ids = construct_pool(query, records)
        if not (POOL_MIN <= len(record_ids) <= POOL_MAX):
            raise ValueError(
                f"{query['query_id']} pool size {len(record_ids)} outside {POOL_MIN}-{POOL_MAX}"
            )
        rows.append(
            {
                "query_id": query["query_id"],
                "family_id": query["family_id"],
                "split": query["split"],
                "construction_rule_id": POOL_RULE_ID,
                "record_ids": record_ids,
                "pool_size": len(record_ids),
            }
        )
    return rows


def pool_rule_payload() -> dict[str, Any]:
    return dict(POOL_RULE)


def pool_rule_sha256() -> str:
    return sha256_canonical(pool_rule_payload())
