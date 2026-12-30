"""Load and validate the Semantic Linking benchmark. No scoring."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .candidate_pool import construct_all_pools
from .policy import (
    DATA_DIR,
    DEV_FAMILY_COUNT,
    FINAL_FAMILY_COUNT,
    FORBIDDEN_PATH_MARKERS,
    HARD_CATEGORIES,
    LABELS,
    POOL_MAX,
    POOL_MIN,
    REQUIRED_CATEGORIES,
    ROOT,
    TOTAL_FAMILY_COUNT,
)

ER_DATA = (
    ROOT
    / "experiments"
    / "embeddings"
    / "candidate_generation"
    / "evidence_retrieval"
    / "data"
)


def refuse_forbidden_path(path: Path | str) -> Path:
    resolved = Path(path).resolve()
    rendered = str(resolved).lower()
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker.lower() in rendered:
            if "candidate_generation" in rendered and marker == "semantic_decision":
                continue
            raise ValueError(f"semantic linking must not use forbidden path marker {marker}: {resolved}")
    return resolved


def load_json(path: Path) -> Any:
    refuse_forbidden_path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    refuse_forbidden_path(path)
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def load_events(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_jsonl(data_dir / "events.jsonl")
    ids = [row["event_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate event_id")
    return rows


def load_queries(split: str, data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    if split not in {"development", "final"}:
        raise ValueError(f"unknown split {split}")
    rows = load_jsonl(data_dir / f"{split}.jsonl")
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"{row.get('query_id')} split mismatch")
    return rows


def load_relevance(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_jsonl(data_dir / "relevance.jsonl")
    for row in rows:
        if row["label"] not in LABELS:
            raise ValueError(f"invalid label {row['label']}")
    return rows


def load_families(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    return load_json(data_dir / "families.json")


def load_candidate_pools(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    payload = load_json(data_dir / "candidate_pools.json")
    return payload["pools"] if isinstance(payload, dict) else payload


def load_pool_rule(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    return load_json(data_dir / "pool_construction_rule.json")


def refuse_final_scoring(split: str) -> None:
    if split == "final":
        raise ValueError("SEALED_UNOPENED: final scoring is not authorised")


def relevance_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, set[str]]]:
    index: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"RELEVANT": set(), "IRRELEVANT": set(), "AMBIGUOUS": set(), "HARD_NEGATIVE": set()}
    )
    for row in rows:
        index[row["query_id"]][row["label"]].add(row["event_id"])
        if row.get("hard_negative"):
            index[row["query_id"]]["HARD_NEGATIVE"].add(row["event_id"])
    return index


def _texts_from_jsonl_raw(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    texts: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            continue
        for key in ("text", "query_text", "body"):
            if key in row and isinstance(row[key], str):
                texts.add(row[key].strip())
    return texts


def historical_forbidden_texts() -> set[str]:
    texts: set[str] = set()
    for name in ("corpus.jsonl", "development.jsonl", "final.jsonl"):
        texts |= _texts_from_jsonl_raw(ER_DATA / name)
    sd = ROOT / "experiments" / "embeddings" / "semantic_decision"
    for jsonl in sd.rglob("*.jsonl"):
        texts |= _texts_from_jsonl_raw(jsonl)
    return {t for t in texts if t}


def validate_benchmark(data_dir: Path = DATA_DIR) -> None:
    events = load_events(data_dir)
    development = load_queries("development", data_dir)
    final = load_queries("final", data_dir)
    relevance = load_relevance(data_dir)
    families = load_families(data_dir)["families"]
    pools = load_candidate_pools(data_dir)
    event_by_id = {row["event_id"]: row for row in events}
    queries = development + final
    query_by_id = {row["query_id"]: row for row in queries}

    if len(development) != DEV_FAMILY_COUNT:
        raise ValueError("development family count mismatch")
    if len(final) != FINAL_FAMILY_COUNT:
        raise ValueError("final family count mismatch")
    if len(families) != TOTAL_FAMILY_COUNT:
        raise ValueError("family count mismatch")

    roots = [row["root_id"] for row in families]
    if len(roots) != len(set(roots)):
        raise ValueError("duplicate root_id")
    dev_roots = {row["root_id"] for row in development}
    final_roots = {row["root_id"] for row in final}
    if dev_roots & final_roots:
        raise ValueError("dev/final root leakage")

    categories = {row["category"] for row in families}
    if set(REQUIRED_CATEGORIES) - categories:
        raise ValueError(f"missing categories {set(REQUIRED_CATEGORIES) - categories}")

    rebuilt = {row["query_id"]: row["event_ids"] for row in construct_all_pools(queries, events)}
    pool_by_query = {row["query_id"]: row["event_ids"] for row in pools}
    if rebuilt != pool_by_query:
        raise ValueError("frozen candidate pools do not match deterministic reconstruction")

    rel = relevance_index(relevance)
    forbidden = historical_forbidden_texts()
    for query in queries:
        qid = query["query_id"]
        pool = set(pool_by_query[qid])
        if not (POOL_MIN <= len(pool) <= POOL_MAX):
            raise ValueError(f"{qid} pool size out of bounds")
        if not rel[qid]["RELEVANT"]:
            raise ValueError(f"{qid} has no RELEVANT event")
        if not rel[qid]["RELEVANT"] <= pool:
            raise ValueError(f"{qid} gold event not in candidate pool")
        if not rel[qid]["HARD_NEGATIVE"]:
            raise ValueError(f"{qid} missing hard negatives")
        if query["text"].strip() in forbidden:
            raise ValueError(f"{qid} reuses a forbidden historical text")
        for event_id in pool:
            if event_by_id[event_id]["text"].strip() in forbidden:
                raise ValueError(f"{event_id} reuses a forbidden historical text")

    for row in families:
        if row["category"] in HARD_CATEGORIES and len(row.get("hard_negative_event_ids") or []) < 2:
            raise ValueError(f"{row['family_id']} hard category needs >=2 hard negatives")
        q = query_by_id[row["query_id"]]
        if q["root_id"] != row["root_id"]:
            raise ValueError("family/query root mismatch")
