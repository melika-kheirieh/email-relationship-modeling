"""Development-only retrieval evaluation. Final remains SEALED_UNOPENED."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from .bm25 import BM25Index
from .cache import VectorCache
from .data import (
    load_corpus,
    load_families,
    load_queries,
    load_relevance,
    refuse_final_scoring,
    relevance_index,
    validate_benchmark,
)
from .encode import resolve_vectors
from .hashing import canonical_json, sha256_file
from .metrics import aggregate_metrics, family_outcome, genuine_win, query_metrics
from .policy import (
    AMENDMENT_ID,
    AMENDMENT_REASON,
    CACHE_DIR,
    DATA_DIR,
    DEVELOPMENT_OPENING_GATE,
    DEVELOPMENT_PRE_AMENDMENT_PATH,
    DEVELOPMENT_RESULTS_PATH,
    EXPECTED_DATASET_HASHES,
    FINAL_STATUS,
    FREEZE_MANIFEST_PATH,
    HARD_CATEGORIES,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    RUNS_DIR,
)
from .ranking import rank_by_cosine
from .rrf import fuse_rankings


def _add_src_path() -> None:
    src = str(Path(__file__).resolve().parent)
    if src not in sys.path:
        sys.path.insert(0, src)


def load_freeze() -> dict[str, Any]:
    return json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))


def assert_freeze_matches() -> dict[str, Any]:
    freeze = load_freeze()
    expected = {
        "corpus": sha256_file(DATA_DIR / "corpus.jsonl"),
        "development": sha256_file(DATA_DIR / "development.jsonl"),
        "final": sha256_file(DATA_DIR / "final.jsonl"),
        "relevance": sha256_file(DATA_DIR / "relevance.jsonl"),
        "families": sha256_file(DATA_DIR / "families.json"),
    }
    for key, digest in expected.items():
        if freeze["hashes"][key] != digest:
            raise ValueError(f"freeze hash mismatch for {key}")
        if digest != EXPECTED_DATASET_HASHES[key]:
            raise ValueError(f"STOP: dataset hash changed for {key}")
    if freeze["final_status"] != FINAL_STATUS:
        raise ValueError("final_status is not SEALED_UNOPENED")
    return freeze


def _ids(ranked: list[tuple[str, float]]) -> list[str]:
    return [doc_id for doc_id, _score in ranked]


def evaluate_development(
    *,
    model_loader: Callable[[], Any] | None = None,
    cache: VectorCache | None = None,
) -> dict[str, Any]:
    refuse_final_scoring("development")  # no-op; documents the only authorised split
    freeze = assert_freeze_matches()
    validate_benchmark()
    corpus = load_corpus()
    queries = load_queries("development")
    relevance = load_relevance()
    families_payload = load_families()
    family_by_query = {row["query_id"]: row for row in families_payload["families"]}
    rel = relevance_index(relevance)
    cache = cache or VectorCache(CACHE_DIR)

    corpus_pairs = [(row["doc_id"], row["text"]) for row in corpus]
    bm25_index = BM25Index(corpus_pairs)

    corpus_texts = [row["text"] for row in corpus]
    query_texts = [row["text"] for row in queries]
    encode_started = time.perf_counter()
    documents = resolve_vectors(
        corpus_texts, role=ROLE_DOCUMENT, cache=cache, model_loader=model_loader
    )
    queries_enc = resolve_vectors(
        query_texts,
        role=ROLE_QUERY,
        cache=cache,
        model_loader=model_loader,
        backend=documents.backend,
    )
    encode_wall = time.perf_counter() - encode_started
    model_loaded = documents.model_loaded or queries_enc.model_loaded
    encode_seconds = (documents.encode_seconds or 0.0) + (queries_enc.encode_seconds or 0.0)

    corpus_vectors = [(row["doc_id"], documents.vectors[row["text"]]) for row in corpus]
    family_rows: list[dict[str, Any]] = []
    per_candidate_rows: dict[str, list[dict[str, Any]]] = {
        "bm25": [],
        "embedding": [],
        "rrf": [],
    }
    ranking_artifacts: list[dict[str, Any]] = []

    for query in queries:
        qid = query["query_id"]
        relevant = rel[qid]["RELEVANT"]
        hard = rel[qid]["HARD_NEGATIVE"]
        ambiguous = rel[qid]["AMBIGUOUS"]
        bm25_ranked = bm25_index.score(query["text"])
        emb_ranked = rank_by_cosine(queries_enc.vectors[query["text"]], corpus_vectors)
        rrf_ranked = fuse_rankings({"bm25": bm25_ranked, "embedding": emb_ranked})
        by_candidate = {
            "bm25": _ids(bm25_ranked),
            "embedding": _ids(emb_ranked),
            "rrf": _ids(rrf_ranked),
        }
        metrics_by_candidate = {}
        for name, ids in by_candidate.items():
            qm = query_metrics(
                ids,
                relevant,
                hard,
                corpus_size=len(corpus),
                ambiguous=ambiguous,
            )
            metrics_by_candidate[name] = qm
            per_candidate_rows[name].append(qm)
        outcome = family_outcome(
            metrics_by_candidate["bm25"]["first_relevant_rank"],
            metrics_by_candidate["embedding"]["first_relevant_rank"],
            metrics_by_candidate["rrf"]["first_relevant_rank"],
        )
        family_meta = family_by_query[qid]
        family_rows.append(
            {
                "query_id": qid,
                "family_id": query["family_id"],
                "root_id": query["root_id"],
                "category": query["category"],
                "split": "development",
                "outcome": outcome,
                "bm25_first_relevant_rank": metrics_by_candidate["bm25"]["first_relevant_rank"],
                "embedding_first_relevant_rank": metrics_by_candidate["embedding"]["first_relevant_rank"],
                "rrf_first_relevant_rank": metrics_by_candidate["rrf"]["first_relevant_rank"],
                "bm25_relevant_ids_at_3": metrics_by_candidate["bm25"]["relevant_ids_at_3"],
                "embedding_relevant_ids_at_3": metrics_by_candidate["embedding"]["relevant_ids_at_3"],
                "rrf_relevant_ids_at_3": metrics_by_candidate["rrf"]["relevant_ids_at_3"],
                "bm25_relevant_ids_at_5": metrics_by_candidate["bm25"]["relevant_ids_at_5"],
                "embedding_relevant_ids_at_5": metrics_by_candidate["embedding"]["relevant_ids_at_5"],
                "rrf_relevant_ids_at_5": metrics_by_candidate["rrf"]["relevant_ids_at_5"],
                "bm25_top_hard_negative": metrics_by_candidate["bm25"]["top_hard_negative"],
                "embedding_top_hard_negative": metrics_by_candidate["embedding"]["top_hard_negative"],
                "rrf_top_hard_negative": metrics_by_candidate["rrf"]["top_hard_negative"],
                "embedding_genuine_win_over_bm25": genuine_win(
                    metrics_by_candidate["embedding"]["first_relevant_rank"],
                    metrics_by_candidate["bm25"]["first_relevant_rank"],
                ),
                "rrf_genuine_win_over_bm25": genuine_win(
                    metrics_by_candidate["rrf"]["first_relevant_rank"],
                    metrics_by_candidate["bm25"]["first_relevant_rank"],
                ),
                "independence_notes": family_meta.get("independence_notes"),
            }
        )
        ranking_artifacts.append(
            {
                "query_id": qid,
                "bm25_top10": by_candidate["bm25"][:10],
                "embedding_top10": by_candidate["embedding"][:10],
                "rrf_top10": by_candidate["rrf"][:10],
                "bm25_scores_top10": bm25_ranked[:10],
                "embedding_scores_top10": emb_ranked[:10],
                "rrf_scores_top10": rrf_ranked[:10],
            }
        )

    overall = {name: aggregate_metrics(rows) for name, rows in per_candidate_rows.items()}
    by_category: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    grouped: dict[str, dict[str, list]] = defaultdict(lambda: {"bm25": [], "embedding": [], "rrf": []})
    for family, query in zip(family_rows, queries, strict=True):
        cat = family["category"]
        for name in ("bm25", "embedding", "rrf"):
            grouped[cat][name].append(
                next(
                    row
                    for row, qrow in zip(per_candidate_rows[name], queries, strict=True)
                    if qrow["query_id"] == family["query_id"]
                )
            )
    for cat, mapping in grouped.items():
        by_category[cat] = {name: aggregate_metrics(rows) for name, rows in mapping.items()}

    semantic_win_families = [
        row for row in family_rows if row["embedding_genuine_win_over_bm25"] or row["rrf_genuine_win_over_bm25"]
    ]
    embedding_win_families = [row for row in family_rows if row["embedding_genuine_win_over_bm25"]]
    rrf_win_families = [row for row in family_rows if row["rrf_genuine_win_over_bm25"]]
    lexical_regressions = [
        row
        for row in family_rows
        if row["outcome"] == "LEXICAL_WIN" or genuine_win(row["bm25_first_relevant_rank"], row["embedding_first_relevant_rank"])
    ]
    hard_negative_failures = [
        row
        for row in family_rows
        if any(
            next(
                qrow
                for qrow, query in zip(per_candidate_rows[name], queries, strict=True)
                if query["query_id"] == row["query_id"]
            )["hard_negative_above_all_relevant"]
            for name in ("bm25", "embedding", "rrf")
        )
    ]

    gate = _evaluate_development_gate(
        overall,
        family_rows,
        by_category,
    )

    payload = {
        "split": "development",
        "final_status": FINAL_STATUS,
        "final_rankings_inspected": False,
        "final_scored": False,
        "freeze_config_hash": freeze["config_hash"],
        "hashes": freeze["hashes"],
        "model": freeze["model"],
        "instruction": freeze["instruction"],
        "instruction_sha256": freeze["instruction_sha256"],
        "representation": freeze["representation"],
        "bm25": freeze["bm25"],
        "rrf": freeze["rrf"],
        "cache": {
            "namespace": freeze["cache_namespace"],
            "query_hits": queries_enc.cache_hits,
            "query_misses": queries_enc.cache_misses,
            "query_legacy_reuses": queries_enc.legacy_query_reuses,
            "document_hits": documents.cache_hits,
            "document_misses": documents.cache_misses,
            "hits": queries_enc.cache_hits + documents.cache_hits,
            "misses": queries_enc.cache_misses + documents.cache_misses,
            "model_loaded": model_loaded,
            "lookup_before_model_load": True,
            "encode_seconds": encode_seconds or None,
            "encode_wall_seconds": encode_wall,
            "dimensions": sorted(documents.dimensions | queries_enc.dimensions),
            "mean_l2_norm": (
                sum(documents.norms + queries_enc.norms) / len(documents.norms + queries_enc.norms)
                if documents.norms or queries_enc.norms
                else None
            ),
            "min_l2_norm": min(documents.norms + queries_enc.norms) if documents.norms or queries_enc.norms else None,
            "max_l2_norm": max(documents.norms + queries_enc.norms) if documents.norms or queries_enc.norms else None,
            "truncated": documents.truncated + queries_enc.truncated,
            "document_vectors_reused_from_query_prefix_cache": False,
        },
        "overall": overall,
        "by_category": by_category,
        "families": family_rows,
        "semantic_win_families": [
            {
                "query_id": row["query_id"],
                "category": row["category"],
                "outcome": row["outcome"],
                "embedding_win": row["embedding_genuine_win_over_bm25"],
                "rrf_win": row["rrf_genuine_win_over_bm25"],
            }
            for row in semantic_win_families
        ],
        "lexical_regression_families": [
            {"query_id": row["query_id"], "category": row["category"], "outcome": row["outcome"]}
            for row in lexical_regressions
        ],
        "hard_negative_failures": [
            {"query_id": row["query_id"], "category": row["category"]}
            for row in hard_negative_failures
        ],
        "development_opening_gate": gate,
        "amendments": [
            {
                "id": AMENDMENT_ID,
                "reason": AMENDMENT_REASON,
                "pre_amendment_results": str(DEVELOPMENT_PRE_AMENDMENT_PATH.name),
                "development_already_observed": True,
                "final_rankings_observed": False,
                "benchmark_or_gate_choices_changed": False,
            }
        ],
        "production_integration_authorised": False,
    }
    runs_dir = RUNS_DIR / "development"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "ranking_artifacts.json").write_text(
        canonical_json({"items": ranking_artifacts}) + "\n", encoding="utf-8"
    )
    (runs_dir / "encode_report.json").write_text(
        canonical_json(
            {
                "model_loaded": model_loaded,
                "query_hits": queries_enc.cache_hits,
                "query_misses": queries_enc.cache_misses,
                "query_legacy_reuses": queries_enc.legacy_query_reuses,
                "document_hits": documents.cache_hits,
                "document_misses": documents.cache_misses,
                "lookup_before_model_load": True,
                "encode_seconds": encode_seconds or None,
                "truncated": documents.truncated + queries_enc.truncated,
                "dimensions": sorted(documents.dimensions | queries_enc.dimensions),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    DEVELOPMENT_RESULTS_PATH.write_text(canonical_json(payload) + "\n", encoding="utf-8")
    return payload


def _evaluate_development_gate(
    overall: dict[str, dict[str, Any]],
    family_rows: list[dict[str, Any]],
    by_category: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    def candidate_passes(name: str) -> dict[str, Any]:
        metrics = overall[name]
        wins = [
            row
            for row in family_rows
            if (
                row["embedding_genuine_win_over_bm25"]
                if name == "embedding"
                else row["rrf_genuine_win_over_bm25"]
            )
        ]
        win_categories = {row["category"] for row in wins if row["category"] in HARD_CATEGORIES}
        lexical = by_category.get("lexical_easy", {})
        bm25_lex = lexical.get("bm25", {}).get("recall_at_5")
        cand_lex = lexical.get(name, {}).get("recall_at_5")
        catastrophic = bm25_lex == 1.0 and cand_lex == 0.0
        collapse = metrics["recall_at_5"] < 0.40
        checks = {
            "recall_at_5": metrics["recall_at_5"],
            "recall_at_5_pass": metrics["recall_at_5"] >= DEVELOPMENT_OPENING_GATE["recall_at_5_min"],
            "genuine_semantic_wins": len(wins),
            "genuine_semantic_wins_pass": len(wins)
            >= DEVELOPMENT_OPENING_GATE["min_genuine_semantic_wins_over_bm25"],
            "hard_categories_with_wins": sorted(win_categories),
            "hard_categories_pass": len(win_categories)
            >= DEVELOPMENT_OPENING_GATE["min_hard_categories_with_semantic_wins"],
            "catastrophic_lexical_easy_regression": catastrophic,
            "unrelated_retrieval_collapse": collapse,
        }
        checks["pass"] = (
            checks["recall_at_5_pass"]
            and checks["genuine_semantic_wins_pass"]
            and checks["hard_categories_pass"]
            and not catastrophic
            and not collapse
        )
        return checks

    embedding_gate = candidate_passes("embedding")
    rrf_gate = candidate_passes("rrf")
    opened = embedding_gate["pass"] or rrf_gate["pass"]
    return {
        "frozen_gate": DEVELOPMENT_OPENING_GATE,
        "embedding": embedding_gate,
        "rrf": rrf_gate,
        "open_final_authorised": opened,
        "verdict": "READY_FOR_FINAL_RETRIEVAL_EVAL" if opened else "DO_NOT_OPEN_FINAL",
        "role": "permission_to_open_final_only_not_keep",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="development", choices=["development", "final"])
    args = parser.parse_args(argv)
    if args.split == "final":
        refuse_final_scoring("final")
    evaluate_development()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from exc
