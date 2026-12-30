"""Load and validate the Evidence Retrieval benchmark. No scoring."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .policy import (
    DATA_DIR,
    FORBIDDEN_PATH_MARKERS,
    HARD_CATEGORIES,
    LABELS,
    REQUIRED_CATEGORIES,
    ROOT,
)

FORBIDDEN_SEMANTIC_DECISION = ROOT / "experiments" / "embeddings" / "semantic_decision"
V1_FINAL = FORBIDDEN_SEMANTIC_DECISION / "01_prototype_margin" / "data" / "final_diagnostic.jsonl"
LOCKBOX = ROOT / "tests" / "fixtures" / "adversarial" / "lockbox"


def refuse_forbidden_path(path: Path | str) -> Path:
    resolved = Path(path).resolve()
    rendered = str(resolved).lower()
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker.lower() in rendered:
            if "candidate_generation" in rendered and marker == "semantic_decision":
                continue
            raise ValueError(f"evidence retrieval must not use forbidden path marker {marker}: {resolved}")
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


def load_corpus(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_jsonl(data_dir / "corpus.jsonl")
    ids = [row["doc_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate corpus doc_id")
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


def relevance_index(
    rows: Iterable[dict[str, Any]],
) -> dict[str, dict[str, set[str]]]:
    index: dict[str, dict[str, set[str]]] = defaultdict(lambda: {
        "RELEVANT": set(),
        "IRRELEVANT": set(),
        "AMBIGUOUS": set(),
        "HARD_NEGATIVE": set(),
    })
    for row in rows:
        qid = row["query_id"]
        index[qid][row["label"]].add(row["doc_id"])
        if row.get("hard_negative") is True:
            index[qid]["HARD_NEGATIVE"].add(row["doc_id"])
    return index


def refuse_final_scoring(split: str) -> None:
    if split == "final":
        raise ValueError(
            "final retrieval evaluation is not authorised; final remains SEALED_UNOPENED"
        )


def _read_jsonl_unrestricted(path: Path) -> list[dict[str, Any]]:
    """Read historical files for leakage audit only. Never used for scoring."""
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def historical_semantic_decision_texts() -> set[str]:
    texts: set[str] = set()
    paths = [V1_FINAL]
    v2 = FORBIDDEN_SEMANTIC_DECISION / "02_encoder_comparison" / "data"
    paths.extend(v2 / name for name in ("prototype.jsonl", "threshold_dev.jsonl", "model_screen.jsonl"))
    v3 = FORBIDDEN_SEMANTIC_DECISION / "03_linear_probe" / "data"
    paths.extend(v3 / name for name in ("development.jsonl", "confirmation.jsonl"))
    for path in paths:
        if not path.is_file():
            continue
        for row in _read_jsonl_unrestricted(path):
            if "text" in row:
                texts.add(str(row["text"]))
    return texts


def validate_benchmark(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    corpus = load_corpus(data_dir)
    development = load_queries("development", data_dir)
    final = load_queries("final", data_dir)
    relevance = load_relevance(data_dir)
    families_payload = load_families(data_dir)
    families = families_payload["families"]
    if not (90 <= len(corpus) <= 130):
        raise ValueError(f"corpus size {len(corpus)} outside 90-130")
    if not (8 <= len(development) <= 10):
        raise ValueError(f"development family count {len(development)} outside 8-10")
    if not (16 <= len(final) <= 20):
        raise ValueError(f"final family count {len(final)} outside 16-20")
    n_families = len(development) + len(final)
    if not (24 <= n_families <= 30):
        raise ValueError(f"family count {n_families} outside 24-30")
    categories = {row["category"] for row in development + final}
    missing = [c for c in REQUIRED_CATEGORIES if c not in categories]
    if missing:
        raise ValueError(f"missing required categories: {missing}")
    roots_dev = {row["root_id"] for row in development}
    roots_final = {row["root_id"] for row in final}
    overlap = roots_dev & roots_final
    if overlap:
        raise ValueError(f"dev/final root overlap: {sorted(overlap)}")
    query_ids = {row["query_id"] for row in development + final}
    family_query_ids = {row["query_id"] for row in families}
    if query_ids != family_query_ids:
        raise ValueError("families.json query_id set does not match split files")
    rel_by_q = relevance_index(relevance)
    for row in development + final:
        qid = row["query_id"]
        if not rel_by_q[qid]["RELEVANT"]:
            raise ValueError(f"{qid} has no RELEVANT items")
        if not rel_by_q[qid]["HARD_NEGATIVE"]:
            raise ValueError(f"{qid} has no hard negatives")
    historical = historical_semantic_decision_texts()
    authored = [row["text"] for row in corpus + development + final]
    copied = [text for text in authored if text in historical]
    if copied:
        raise ValueError("benchmark reused semantic-decision text")
    if LOCKBOX.exists() and any("lockbox" in str(data_dir).lower() for _ in [0]):
        raise ValueError("data dir must not be the lockbox")
    unused_hard = [c for c in HARD_CATEGORIES if c not in categories]
    if unused_hard:
        raise ValueError(f"hard categories missing: {unused_hard}")
    return {
        "corpus": len(corpus),
        "development": len(development),
        "final": len(final),
        "relevance": len(relevance),
        "families": len(families),
        "categories": sorted(categories),
    }
