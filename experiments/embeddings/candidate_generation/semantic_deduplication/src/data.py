"""Load and validate the Semantic Deduplication benchmark. No scoring."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .candidate_pool import construct_all_pools
from .policy import (
    DATA_DIR,
    DEV_FAMILY_COUNT,
    DEV_MATCH_COUNT,
    DEV_NO_MATCH_COUNT,
    FINAL_FAMILY_COUNT,
    FINAL_MATCH_COUNT,
    FINAL_NO_MATCH_COUNT,
    FORBIDDEN_PATH_MARKERS,
    HARD_MATCH_CATEGORIES,
    LABELS,
    MATCH_CATEGORIES,
    NO_MATCH_CATEGORIES,
    POOL_MAX,
    POOL_MEDIAN_MAX,
    POOL_MEDIAN_MIN,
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
SL_DATA = (
    ROOT
    / "experiments"
    / "embeddings"
    / "candidate_generation"
    / "semantic_linking"
    / "data"
)


def refuse_forbidden_path(path: Path | str) -> Path:
    resolved = Path(path).resolve()
    rendered = str(resolved).lower()
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker.lower() in rendered:
            if "candidate_generation" in rendered and marker == "semantic_decision":
                continue
            raise ValueError(f"semantic deduplication must not use forbidden path marker {marker}: {resolved}")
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


def load_records(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_jsonl(data_dir / "records.jsonl")
    ids = [row["record_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate record_id")
    return rows


def load_queries(split: str, data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    if split not in {"development", "final"}:
        raise ValueError(f"unknown split {split}")
    rows = load_jsonl(data_dir / f"{split}.jsonl")
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"{row.get('query_id')} split mismatch")
    return rows


def load_labels(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_jsonl(data_dir / "labels.jsonl")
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


def label_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, set[str]]]:
    index: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {
            "DUPLICATE": set(),
            "DISTINCT": set(),
            "AMBIGUOUS": set(),
            "HARD_NEGATIVE": set(),
            "DANGEROUS": set(),
        }
    )
    for row in rows:
        index[row["query_id"]][row["label"]].add(row["record_id"])
        if row.get("hard_negative"):
            index[row["query_id"]]["HARD_NEGATIVE"].add(row["record_id"])
        if row.get("dangerous_near_duplicate"):
            index[row["query_id"]]["DANGEROUS"].add(row["record_id"])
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
    for name in ("events.jsonl", "development.jsonl", "final.jsonl"):
        texts |= _texts_from_jsonl_raw(SL_DATA / name)
    sd = ROOT / "experiments" / "embeddings" / "semantic_decision"
    for jsonl in sd.rglob("*.jsonl"):
        texts |= _texts_from_jsonl_raw(jsonl)
    return {t for t in texts if t}


def validate_benchmark(data_dir: Path = DATA_DIR) -> None:
    records = load_records(data_dir)
    development = load_queries("development", data_dir)
    final = load_queries("final", data_dir)
    labels = load_labels(data_dir)
    families = load_families(data_dir)["families"]
    pools = load_candidate_pools(data_dir)
    record_by_id = {row["record_id"]: row for row in records}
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

    dev_kinds = Counter(row["family_kind"] for row in development)
    final_kinds = Counter(row["family_kind"] for row in final)
    if dev_kinds["MATCH"] != DEV_MATCH_COUNT or dev_kinds["NO_MATCH"] != DEV_NO_MATCH_COUNT:
        raise ValueError("development MATCH/NO_MATCH counts mismatch")
    if final_kinds["MATCH"] != FINAL_MATCH_COUNT or final_kinds["NO_MATCH"] != FINAL_NO_MATCH_COUNT:
        raise ValueError("final MATCH/NO_MATCH counts mismatch")

    rebuilt = {row["query_id"]: row["record_ids"] for row in construct_all_pools(queries, records)}
    pool_by_query = {row["query_id"]: row["record_ids"] for row in pools}
    if rebuilt != pool_by_query:
        raise ValueError("frozen candidate pools do not match deterministic reconstruction")

    sizes = [len(ids) for ids in pool_by_query.values()]
    import statistics

    median = statistics.median(sizes)
    if min(sizes) < POOL_MIN or max(sizes) > POOL_MAX:
        raise ValueError("pool size outside bounds")
    if not (POOL_MEDIAN_MIN <= median <= POOL_MEDIAN_MAX):
        raise ValueError(f"pool median {median} outside {POOL_MEDIAN_MIN}-{POOL_MEDIAN_MAX}")

    rel = label_index(labels)
    forbidden = historical_forbidden_texts()
    for query in queries:
        qid = query["query_id"]
        pool = set(pool_by_query[qid])
        incoming = query["incoming_record_id"]
        if incoming in pool:
            raise ValueError(f"{qid} incoming record leaked into candidate pool")
        if query["text"].strip() in forbidden:
            raise ValueError(f"{qid} reuses a forbidden historical text")
        kind = query["family_kind"]
        if kind == "MATCH":
            if not rel[qid]["DUPLICATE"]:
                raise ValueError(f"{qid} MATCH family has no DUPLICATE")
            if not rel[qid]["DUPLICATE"] <= pool:
                raise ValueError(f"{qid} DUPLICATE not in candidate pool")
            if query["category"] not in MATCH_CATEGORIES:
                raise ValueError(f"{qid} MATCH category mismatch")
        elif kind == "NO_MATCH":
            if rel[qid]["DUPLICATE"]:
                raise ValueError(f"{qid} NO_MATCH family contains DUPLICATE")
            if query["category"] not in NO_MATCH_CATEGORIES:
                raise ValueError(f"{qid} NO_MATCH category mismatch")
        else:
            raise ValueError(f"{qid} unknown family_kind")
        if not rel[qid]["HARD_NEGATIVE"]:
            raise ValueError(f"{qid} missing hard negatives")
        if not rel[qid]["HARD_NEGATIVE"] <= pool:
            raise ValueError(f"{qid} hard negative not in pool")
        for record_id in pool:
            if record_by_id[record_id]["text"].strip() in forbidden:
                raise ValueError(f"{record_id} reuses a forbidden historical text")
        labeled = rel[qid]["DUPLICATE"] | rel[qid]["DISTINCT"] | rel[qid]["AMBIGUOUS"]
        if labeled != pool:
            raise ValueError(f"{qid} labels do not cover the frozen pool exactly")
        for record_id in rel[qid]["DANGEROUS"]:
            if record_id in rel[qid]["DUPLICATE"]:
                raise ValueError(f"{qid} DUPLICATE marked dangerous_near_duplicate")
            if record_id not in rel[qid]["DISTINCT"]:
                raise ValueError(f"{qid} dangerous_near_duplicate is not DISTINCT")

    for row in families:
        if row["category"] in HARD_MATCH_CATEGORIES and row["family_kind"] == "MATCH":
            if len(row.get("hard_negative_record_ids") or []) < 2:
                raise ValueError(f"{row['family_id']} hard MATCH family needs >=2 hard negatives")
        q = query_by_id[row["query_id"]]
        if q["root_id"] != row["root_id"]:
            raise ValueError("family/query root mismatch")
        if q["family_kind"] != row["family_kind"]:
            raise ValueError("family/query kind mismatch")
