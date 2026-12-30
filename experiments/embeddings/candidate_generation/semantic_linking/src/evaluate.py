"""Development-only constrained linking evaluation. Final remains SEALED_UNOPENED."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .bm25 import BM25Index
from .bootstrap import paired_bootstrap_delta
from .cache import VectorCache
from .data import (
    load_candidate_pools,
    load_events,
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
    CACHE_DIR,
    DATA_DIR,
    DEVELOPMENT_OPENING_GATE,
    DEVELOPMENT_RESULTS_PATH,
    EXPECTED_DATASET_HASHES,
    FINAL_STATUS,
    FREEZE_MANIFEST_PATH,
    HARD_CATEGORIES,
    NUMERICAL_CATEGORIES,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    RUNS_DIR,
)
from .backend import huggingface_home, pinned_qwen_snapshot
from .ranking import l2_norm, rank_by_cosine
from .rrf import fuse_rankings


def load_freeze() -> dict[str, Any]:
    return json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))


def assert_freeze_matches() -> dict[str, Any]:
    freeze = load_freeze()
    mapping = {
        "events": DATA_DIR / "events.jsonl",
        "development": DATA_DIR / "development.jsonl",
        "final": DATA_DIR / "final.jsonl",
        "relevance": DATA_DIR / "relevance.jsonl",
        "candidate_pools": DATA_DIR / "candidate_pools.json",
        "families": DATA_DIR / "families.json",
    }
    for key, path in mapping.items():
        digest = sha256_file(path)
        if freeze["hashes"][key] != digest:
            raise ValueError(f"freeze hash mismatch for {key}")
        if EXPECTED_DATASET_HASHES and digest != EXPECTED_DATASET_HASHES[key]:
            raise ValueError(f"STOP: dataset hash changed for {key}")
    if freeze["final_status"] != FINAL_STATUS:
        raise ValueError("final_status is not SEALED_UNOPENED")
    if freeze.get("final_scored") is True:
        raise ValueError("final_scored must remain false")
    return freeze


def _ids(ranked: list[tuple[str, float]]) -> list[str]:
    return [doc_id for doc_id, _score in ranked]


def _apply_development_gate(
    overall: dict[str, dict[str, Any]],
    family_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    lexical = [row for row in family_rows if row["category"] == "lexical_easy"]
    same_entity = [row for row in family_rows if row["category"] == "same_entity_wrong_event"]
    checks = {}
    passed_any = False
    for name in ("embedding", "rrf"):
        metrics = overall[name]
        if name == "embedding":
            win_rows = [row for row in family_rows if row["embedding_genuine_win_over_bm25"]]
        else:
            win_rows = [row for row in family_rows if row["rrf_genuine_win_over_bm25"]]
        hard_cats = sorted({row["category"] for row in win_rows if row["category"] in HARD_CATEGORIES})
        lex_fail = False
        if lexical:
            bm25_r1 = sum(1.0 if row["bm25_first_relevant_rank"] == 1 else 0.0 for row in lexical) / len(lexical)
            cand_r1 = sum(
                1.0
                if row["embedding_first_relevant_rank" if name == "embedding" else "rrf_first_relevant_rank"]
                == 1
                else 0.0
                for row in lexical
            ) / len(lexical)
            lex_fail = bm25_r1 == 1.0 and cand_r1 == 0.0
        false_link = False
        candidate_wrong_entity_top1 = 0
        bm25_correct_top1 = 0
        for row in same_entity:
            top1 = row["embedding_top1"] if name == "embedding" else row["rrf_top1"]
            if top1 in row["hard_negative_ids"] and top1 not in row["relevant_ids"]:
                candidate_wrong_entity_top1 += 1
            if row["bm25_top1"] in row["relevant_ids"]:
                bm25_correct_top1 += 1
        if same_entity:
            false_link = (
                candidate_wrong_entity_top1 > len(same_entity) / 2 and bm25_correct_top1 > len(same_entity) / 2
            )
        candidate_pass = (
            metrics["recall_at_1"] >= DEVELOPMENT_OPENING_GATE["recall_at_1_min"]
            and metrics["recall_at_3"] >= DEVELOPMENT_OPENING_GATE["recall_at_3_min"]
            and metrics["mrr"] >= DEVELOPMENT_OPENING_GATE["mrr_min"]
            and len(win_rows) >= DEVELOPMENT_OPENING_GATE["min_genuine_semantic_wins_over_bm25"]
            and len(hard_cats) >= DEVELOPMENT_OPENING_GATE["min_hard_categories_with_semantic_wins"]
            and not lex_fail
            and not false_link
        )
        checks[name] = {
            "recall_at_1": metrics["recall_at_1"],
            "recall_at_3": metrics["recall_at_3"],
            "mrr": metrics["mrr"],
            "genuine_semantic_wins": len(win_rows),
            "hard_categories": hard_cats,
            "catastrophic_lexical_easy_regression": lex_fail,
            "repeated_same_entity_wrong_event_false_linking": false_link,
            "passes": candidate_pass,
        }
        passed_any = passed_any or candidate_pass
    verdict = "DEVELOPMENT_COMPLETE_READY_FOR_FINAL" if passed_any else "DEVELOPMENT_REJECTED_DO_NOT_OPEN_FINAL"
    return {
        "verdict": verdict,
        "open_final_authorised": passed_any,
        "checks": checks,
        "gate": DEVELOPMENT_OPENING_GATE,
    }


def evaluate_development(
    *,
    model_loader: Callable[[], Any] | None = None,
    cache: VectorCache | None = None,
) -> dict[str, Any]:
    refuse_final_scoring("development")
    freeze = assert_freeze_matches()
    validate_benchmark()
    events = load_events()
    queries = load_queries("development")
    relevance = load_relevance()
    families_payload = load_families()
    pools = load_candidate_pools()
    family_by_query = {row["query_id"]: row for row in families_payload["families"]}
    pool_by_query = {row["query_id"]: row for row in pools}
    rel = relevance_index(relevance)
    event_by_id = {row["event_id"]: row for row in events}
    cache = cache or VectorCache(CACHE_DIR)
    development_query_ids = {row["query_id"] for row in queries}
    development_event_ids: list[str] = []
    seen_event_ids: set[str] = set()
    for pool in pools:
        if pool["query_id"] not in development_query_ids:
            continue
        for event_id in pool["event_ids"]:
            if event_id not in seen_event_ids:
                seen_event_ids.add(event_id)
                development_event_ids.append(event_id)
    event_texts = [event_by_id[event_id]["text"] for event_id in development_event_ids]
    query_texts = [row["text"] for row in queries]
    snapshot = pinned_qwen_snapshot()
    encode_started = time.perf_counter()
    documents = resolve_vectors(
        event_texts, role=ROLE_DOCUMENT, cache=cache, model_loader=model_loader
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

    def _boom_loader() -> Any:
        raise AssertionError("replay must not instantiate Qwen on 100% cache hit")

    replay_started = time.perf_counter()
    replay_documents = resolve_vectors(
        event_texts, role=ROLE_DOCUMENT, cache=cache, model_loader=_boom_loader
    )
    replay_queries = resolve_vectors(
        query_texts, role=ROLE_QUERY, cache=cache, model_loader=_boom_loader
    )
    replay_seconds = time.perf_counter() - replay_started
    if replay_documents.model_loaded or replay_queries.model_loaded:
        raise RuntimeError("replay loaded Qwen despite a complete vector cache")
    if replay_documents.cache_misses or replay_queries.cache_misses:
        raise RuntimeError("replay observed cache misses")
    all_vectors = list(documents.vectors.values()) + list(queries_enc.vectors.values())
    norms = [l2_norm(vector) for vector in all_vectors]

    family_rows: list[dict[str, Any]] = []
    per_candidate_rows: dict[str, list[dict[str, Any]]] = {
        "bm25": [],
        "embedding": [],
        "rrf": [],
    }
    ranking_artifacts: list[dict[str, Any]] = []
    numerical_rows: list[dict[str, Any]] = []

    for query in queries:
        qid = query["query_id"]
        pool_ids = list(pool_by_query[qid]["event_ids"])
        pool_pairs = [(eid, event_by_id[eid]["text"]) for eid in pool_ids]
        pool_vectors = [(eid, documents.vectors[event_by_id[eid]["text"]]) for eid in pool_ids]
        relevant = rel[qid]["RELEVANT"]
        hard = rel[qid]["HARD_NEGATIVE"]
        ambiguous = rel[qid]["AMBIGUOUS"]
        bm25_ranked = BM25Index(pool_pairs).score(query["text"])
        emb_ranked = rank_by_cosine(queries_enc.vectors[query["text"]], pool_vectors)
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
                pool_size=len(pool_ids),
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
        row = {
            "query_id": qid,
            "family_id": query["family_id"],
            "root_id": query["root_id"],
            "category": query["category"],
            "split": "development",
            "pool_size": len(pool_ids),
            "outcome": outcome,
            "relevant_ids": sorted(relevant),
            "hard_negative_ids": sorted(hard),
            "bm25_first_relevant_rank": metrics_by_candidate["bm25"]["first_relevant_rank"],
            "embedding_first_relevant_rank": metrics_by_candidate["embedding"]["first_relevant_rank"],
            "rrf_first_relevant_rank": metrics_by_candidate["rrf"]["first_relevant_rank"],
            "bm25_top1": metrics_by_candidate["bm25"]["top1"],
            "embedding_top1": metrics_by_candidate["embedding"]["top1"],
            "rrf_top1": metrics_by_candidate["rrf"]["top1"],
            "bm25_relevant_ids_at_1": metrics_by_candidate["bm25"]["relevant_ids_at_1"],
            "embedding_relevant_ids_at_1": metrics_by_candidate["embedding"]["relevant_ids_at_1"],
            "rrf_relevant_ids_at_1": metrics_by_candidate["rrf"]["relevant_ids_at_1"],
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
            "numerical_attribute_family": query["category"] in NUMERICAL_CATEGORIES
            or bool(family_meta.get("numerical_hard_negative")),
            "independence_notes": family_meta.get("independence_notes"),
        }
        family_rows.append(row)
        ranking_artifacts.append(
            {
                "query_id": qid,
                "pool_size": len(pool_ids),
                "bm25_ranked": by_candidate["bm25"],
                "embedding_ranked": by_candidate["embedding"],
                "rrf_ranked": by_candidate["rrf"],
            }
        )
        if row["numerical_attribute_family"]:
            gold = sorted(relevant)
            numerical_rows.append(
                {
                    "query_id": qid,
                    "category": query["category"],
                    "gold_event_ids": gold,
                    "embedding_top1": row["embedding_top1"],
                    "embedding_ranks_wrong_numerical_instance_first": (
                        row["embedding_top1"] not in relevant and row["embedding_top1"] in hard
                    ),
                    "bm25_top1": row["bm25_top1"],
                    "rrf_top1": row["rrf_top1"],
                }
            )

    overall = {name: aggregate_metrics(rows) for name, rows in per_candidate_rows.items()}
    qwen_mrr = [float(row["mrr"]) for row in per_candidate_rows["embedding"]]
    bm25_mrr = [float(row["mrr"]) for row in per_candidate_rows["bm25"]]
    rrf_mrr = [float(row["mrr"]) for row in per_candidate_rows["rrf"]]
    qwen_r1 = [float(row["recall_at_1"]) for row in per_candidate_rows["embedding"]]
    bm25_r1 = [float(row["recall_at_1"]) for row in per_candidate_rows["bm25"]]
    rrf_r1 = [float(row["recall_at_1"]) for row in per_candidate_rows["rrf"]]
    bootstrap = {
        "qwen_minus_bm25_mrr": paired_bootstrap_delta(qwen_mrr, bm25_mrr),
        "rrf_minus_bm25_mrr": paired_bootstrap_delta(rrf_mrr, bm25_mrr),
        "qwen_minus_bm25_recall_at_1": paired_bootstrap_delta(qwen_r1, bm25_r1),
        "rrf_minus_bm25_recall_at_1": paired_bootstrap_delta(rrf_r1, bm25_r1),
    }
    qwen_wins = sum(1 for row in family_rows if row["embedding_genuine_win_over_bm25"])
    bm25_wins = sum(
        1
        for row in family_rows
        if genuine_win(row["bm25_first_relevant_rank"], row["embedding_first_relevant_rank"])
    )
    ties = len(family_rows) - qwen_wins - bm25_wins
    gate = _apply_development_gate(overall, family_rows)
    win_families = [
        {
            "query_id": row["query_id"],
            "category": row["category"],
            "embedding_win": row["embedding_genuine_win_over_bm25"],
            "rrf_win": row["rrf_genuine_win_over_bm25"],
            "outcome": row["outcome"],
        }
        for row in family_rows
        if row["embedding_genuine_win_over_bm25"] or row["rrf_genuine_win_over_bm25"]
    ]

    result = {
        "experiment_id": "semantic_linking_v1",
        "split": "development",
        "final_status": FINAL_STATUS,
        "final_scored": False,
        "final_rankings_inspected": False,
        "production_integration_authorised": False,
        "development_status": gate["verdict"],
        "development_opening_gate": gate,
        "overall": overall,
        "deltas": {
            "qwen_minus_bm25_mrr": overall["embedding"]["mrr"] - overall["bm25"]["mrr"],
            "qwen_minus_bm25_recall_at_1": overall["embedding"]["recall_at_1"] - overall["bm25"]["recall_at_1"],
            "rrf_minus_bm25_mrr": overall["rrf"]["mrr"] - overall["bm25"]["mrr"],
            "rrf_minus_bm25_recall_at_1": overall["rrf"]["recall_at_1"] - overall["bm25"]["recall_at_1"],
        },
        "bootstrap": bootstrap,
        "family_win_counts": {
            "qwen_genuine_wins_over_bm25": qwen_wins,
            "bm25_genuine_wins_over_qwen": bm25_wins,
            "ties_or_non_genuine": ties,
        },
        "semantic_win_families": win_families,
        "families": family_rows,
        "numerical_hard_negative_analysis": numerical_rows,
        "cache": {
            "namespace": "semantic_linking_v1",
            "resolved_hf_home": str(huggingface_home()),
            "resolved_snapshot_path": str(snapshot),
            "document_hits": documents.cache_hits,
            "document_misses": documents.cache_misses,
            "query_hits": queries_enc.cache_hits,
            "query_misses": queries_enc.cache_misses,
            "lookup_before_model_load": documents.lookup_before_model_load
            and queries_enc.lookup_before_model_load,
            "model_loaded": model_loaded,
            "encode_seconds": encode_seconds,
            "encode_wall_seconds": encode_wall,
            "first_encoding_runtime_seconds": encode_seconds,
            "replay_cache_runtime_seconds": replay_seconds,
            "replay_model_loaded": False,
            "replay_document_hits": replay_documents.cache_hits,
            "replay_document_misses": replay_documents.cache_misses,
            "replay_query_hits": replay_queries.cache_hits,
            "replay_query_misses": replay_queries.cache_misses,
            "dimensions": sorted(documents.dimensions | queries_enc.dimensions),
            "truncated": documents.truncated + queries_enc.truncated,
            "n_development_events_encoded": len(event_texts),
            "n_development_queries_encoded": len(query_texts),
            "mean_l2_norm": (sum(norms) / len(norms)) if norms else None,
            "min_l2_norm": min(norms) if norms else None,
            "max_l2_norm": max(norms) if norms else None,
            "fresh_model_download": False,
        },
        "freeze_hashes": freeze["hashes"],
    }
    DEVELOPMENT_RESULTS_PATH.write_text(canonical_json(result) + "\n", encoding="utf-8")
    run_dir = RUNS_DIR / "development"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rankings.json").write_text(canonical_json(ranking_artifacts) + "\n", encoding="utf-8")
    (run_dir / "results.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="development")
    args = parser.parse_args(argv)
    if args.split != "development":
        print("SEALED_UNOPENED: final scoring is not authorised", file=sys.stderr)
        return 2
    result = evaluate_development()
    print(result["development_status"])
    print("bm25", result["overall"]["bm25"])
    print("embedding", result["overall"]["embedding"])
    print("rrf", result["overall"]["rrf"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
