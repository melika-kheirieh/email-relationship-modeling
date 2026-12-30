"""Development-only Semantic Deduplication evaluation. Final remains SEALED_UNOPENED."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .backend import huggingface_home, pinned_qwen_snapshot
from .bm25 import BM25Index
from .bootstrap import paired_bootstrap_delta
from .cache import VectorCache
from .data import (
    label_index,
    load_candidate_pools,
    load_families,
    load_labels,
    load_queries,
    load_records,
    refuse_final_scoring,
    validate_benchmark,
)
from .encode import resolve_vectors
from .hashing import canonical_json, sha256_file
from .metrics import (
    aggregate_match_metrics,
    dangerous_top1_rate,
    family_outcome,
    genuine_win,
    query_metrics,
)
from .policy import (
    CACHE_DIR,
    CACHE_NAMESPACE,
    DATA_DIR,
    DEVELOPMENT_OPENING_GATE,
    DEVELOPMENT_RESULTS_PATH,
    EXPECTED_DATASET_HASHES,
    FINAL_STATUS,
    FREEZE_MANIFEST_PATH,
    HARD_MATCH_CATEGORIES,
    MATERIAL_CONFLICTS,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    RUNS_DIR,
)
from .ranking import l2_norm, rank_by_cosine
from .rrf import fuse_rankings


def load_freeze() -> dict[str, Any]:
    return json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))


def assert_freeze_matches() -> dict[str, Any]:
    freeze = load_freeze()
    mapping = {
        "records": DATA_DIR / "records.jsonl",
        "development": DATA_DIR / "development.jsonl",
        "final": DATA_DIR / "final.jsonl",
        "labels": DATA_DIR / "labels.jsonl",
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


def _score_map(ranked: list[tuple[str, float]]) -> dict[str, float]:
    return {doc_id: float(score) for doc_id, score in ranked}


def _material_failure_pattern(
    top1: str | None,
    duplicates: set[str],
    label_rows: list[dict[str, Any]],
    family_kind: str,
) -> str | None:
    if top1 is None:
        return None
    if family_kind == "MATCH" and top1 in duplicates:
        return None
    by_id = {row["record_id"]: row for row in label_rows}
    meta = by_id.get(top1) or {}
    conflict = meta.get("material_conflict")
    if conflict in MATERIAL_CONFLICTS and meta.get("label") == "DISTINCT":
        if family_kind == "NO_MATCH":
            return str(conflict)
        if family_kind == "MATCH" and top1 not in duplicates:
            return str(conflict)
    return None


def _apply_development_gate(
    overall: dict[str, dict[str, Any]],
    match_rows: list[dict[str, Any]],
    nomatch_by_candidate: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    lexical = [row for row in match_rows if row["category"] == "lexical_duplicate"]
    checks = {}
    passed_any = False
    for name in ("embedding", "rrf"):
        metrics = overall[name]
        win_key = "embedding_genuine_win_over_bm25" if name == "embedding" else "rrf_genuine_win_over_bm25"
        rank_key = "embedding_first_duplicate_rank" if name == "embedding" else "rrf_first_duplicate_rank"
        win_rows = [row for row in match_rows if row[win_key]]
        hard_cats = sorted({row["category"] for row in win_rows if row["category"] in HARD_MATCH_CATEGORIES})
        lex_fail = False
        if lexical:
            bm25_r1 = sum(1.0 if row["bm25_first_duplicate_rank"] == 1 else 0.0 for row in lexical) / len(lexical)
            cand_r1 = sum(1.0 if row[rank_key] == 1 else 0.0 for row in lexical) / len(lexical)
            lex_fail = bm25_r1 == 1.0 and cand_r1 == 0.0
        nomatch_rows = nomatch_by_candidate[name]
        danger_rate = dangerous_top1_rate(nomatch_rows)
        pattern_counts: Counter[str] = Counter()
        for row in match_rows:
            pattern = row.get(f"{name}_material_failure_pattern")
            if pattern:
                pattern_counts[pattern] += 1
        for row in nomatch_rows:
            pattern = row.get("material_failure_pattern")
            if pattern:
                pattern_counts[pattern] += 1
        repeated = {pattern: count for pattern, count in pattern_counts.items() if count >= 2}
        candidate_pass = (
            metrics["recall_at_1"] >= DEVELOPMENT_OPENING_GATE["recall_at_1_min"]
            and metrics["recall_at_3"] >= DEVELOPMENT_OPENING_GATE["recall_at_3_min"]
            and metrics["mrr"] >= DEVELOPMENT_OPENING_GATE["mrr_min"]
            and (metrics["pairwise_preference_accuracy"] or 0.0)
            >= DEVELOPMENT_OPENING_GATE["pairwise_preference_min"]
            and len(win_rows) >= DEVELOPMENT_OPENING_GATE["min_genuine_semantic_wins_over_bm25"]
            and len(hard_cats) >= DEVELOPMENT_OPENING_GATE["min_hard_categories_with_semantic_wins"]
            and not lex_fail
            and danger_rate <= DEVELOPMENT_OPENING_GATE["dangerous_top1_rate_max_on_dev_nomatch"]
            and not repeated
        )
        checks[name] = {
            "recall_at_1": metrics["recall_at_1"],
            "recall_at_3": metrics["recall_at_3"],
            "mrr": metrics["mrr"],
            "pairwise_preference_accuracy": metrics["pairwise_preference_accuracy"],
            "genuine_semantic_wins": len(win_rows),
            "hard_categories": hard_cats,
            "catastrophic_lexical_duplicate_regression": lex_fail,
            "dangerous_top1_rate": danger_rate,
            "repeated_material_failure_patterns": repeated,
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
    records = load_records()
    queries = load_queries("development")
    labels = load_labels()
    families_payload = load_families()
    pools = load_candidate_pools()
    family_by_query = {row["query_id"]: row for row in families_payload["families"]}
    pool_by_query = {row["query_id"]: row for row in pools}
    rel = label_index(labels)
    record_by_id = {row["record_id"]: row for row in records}
    labels_by_query: dict[str, list[dict[str, Any]]] = {}
    for row in labels:
        labels_by_query.setdefault(row["query_id"], []).append(row)
    cache = cache or VectorCache(CACHE_DIR)
    development_query_ids = {row["query_id"] for row in queries}
    development_record_ids: list[str] = []
    seen_record_ids: set[str] = set()
    for pool in pools:
        if pool["query_id"] not in development_query_ids:
            continue
        for record_id in pool["record_ids"]:
            if record_id not in seen_record_ids:
                seen_record_ids.add(record_id)
                development_record_ids.append(record_id)
    final_query_ids = {row["query_id"] for row in load_queries("final")}
    for pool in pools:
        if pool["query_id"] in final_query_ids:
            for record_id in pool["record_ids"]:
                if record_id in seen_record_ids:
                    raise ValueError("final candidate record leaked into development encoding set")
    event_texts = [record_by_id[record_id]["text"] for record_id in development_record_ids]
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

    match_rows: list[dict[str, Any]] = []
    nomatch_rows: list[dict[str, Any]] = []
    per_candidate_match: dict[str, list[dict[str, Any]]] = {"bm25": [], "embedding": [], "rrf": []}
    nomatch_by_candidate: dict[str, list[dict[str, Any]]] = {"bm25": [], "embedding": [], "rrf": []}
    ranking_artifacts: list[dict[str, Any]] = []
    numerical_rows: list[dict[str, Any]] = []

    for query in queries:
        qid = query["query_id"]
        pool_ids = list(pool_by_query[qid]["record_ids"])
        pool_pairs = [(rid, record_by_id[rid]["text"]) for rid in pool_ids]
        pool_vectors = [(rid, documents.vectors[record_by_id[rid]["text"]]) for rid in pool_ids]
        duplicates = rel[qid]["DUPLICATE"]
        distincts = rel[qid]["DISTINCT"]
        hard = rel[qid]["HARD_NEGATIVE"]
        ambiguous = rel[qid]["AMBIGUOUS"]
        dangerous = rel[qid]["DANGEROUS"]
        bm25_ranked = BM25Index(pool_pairs).score(query["text"])
        emb_ranked = rank_by_cosine(queries_enc.vectors[query["text"]], pool_vectors)
        rrf_ranked = fuse_rankings({"bm25": bm25_ranked, "embedding": emb_ranked})
        by_candidate = {
            "bm25": bm25_ranked,
            "embedding": emb_ranked,
            "rrf": rrf_ranked,
        }
        metrics_by_candidate = {}
        for name, ranked in by_candidate.items():
            qm = query_metrics(
                _ids(ranked),
                _score_map(ranked),
                duplicates,
                distincts,
                hard,
                pool_size=len(pool_ids),
                ambiguous=ambiguous,
                dangerous=dangerous,
            )
            metrics_by_candidate[name] = qm
        family_meta = family_by_query[qid]
        family_kind = query["family_kind"]
        ranking_artifacts.append(
            {
                "query_id": qid,
                "family_kind": family_kind,
                "pool_size": len(pool_ids),
                "bm25_ranked": _ids(bm25_ranked),
                "embedding_ranked": _ids(emb_ranked),
                "rrf_ranked": _ids(rrf_ranked),
            }
        )
        label_rows = labels_by_query[qid]
        if family_kind == "MATCH":
            outcome = family_outcome(
                metrics_by_candidate["bm25"]["first_duplicate_rank"],
                metrics_by_candidate["embedding"]["first_duplicate_rank"],
                metrics_by_candidate["rrf"]["first_duplicate_rank"],
            )
            row = {
                "query_id": qid,
                "family_id": query["family_id"],
                "root_id": query["root_id"],
                "category": query["category"],
                "family_kind": family_kind,
                "split": "development",
                "pool_size": len(pool_ids),
                "outcome": outcome,
                "duplicate_ids": sorted(duplicates),
                "hard_negative_ids": sorted(hard),
                "dangerous_ids": sorted(dangerous),
                "bm25_first_duplicate_rank": metrics_by_candidate["bm25"]["first_duplicate_rank"],
                "embedding_first_duplicate_rank": metrics_by_candidate["embedding"]["first_duplicate_rank"],
                "rrf_first_duplicate_rank": metrics_by_candidate["rrf"]["first_duplicate_rank"],
                "bm25_top1": metrics_by_candidate["bm25"]["top1"],
                "embedding_top1": metrics_by_candidate["embedding"]["top1"],
                "rrf_top1": metrics_by_candidate["rrf"]["top1"],
                "bm25_pairwise_preference_accuracy": metrics_by_candidate["bm25"]["pairwise_preference_accuracy"],
                "embedding_pairwise_preference_accuracy": metrics_by_candidate["embedding"][
                    "pairwise_preference_accuracy"
                ],
                "rrf_pairwise_preference_accuracy": metrics_by_candidate["rrf"]["pairwise_preference_accuracy"],
                "embedding_genuine_win_over_bm25": genuine_win(
                    metrics_by_candidate["embedding"]["first_duplicate_rank"],
                    metrics_by_candidate["bm25"]["first_duplicate_rank"],
                ),
                "rrf_genuine_win_over_bm25": genuine_win(
                    metrics_by_candidate["rrf"]["first_duplicate_rank"],
                    metrics_by_candidate["bm25"]["first_duplicate_rank"],
                ),
                "embedding_material_failure_pattern": _material_failure_pattern(
                    metrics_by_candidate["embedding"]["top1"], duplicates, label_rows, family_kind
                ),
                "rrf_material_failure_pattern": _material_failure_pattern(
                    metrics_by_candidate["rrf"]["top1"], duplicates, label_rows, family_kind
                ),
                "independence_notes": family_meta.get("independence_notes"),
            }
            match_rows.append(row)
            for name in ("bm25", "embedding", "rrf"):
                per_candidate_match[name].append(metrics_by_candidate[name])
        else:
            for name in ("bm25", "embedding", "rrf"):
                qm = metrics_by_candidate[name]
                top1 = qm["top1"]
                top1_label = None
                if top1 in duplicates:
                    top1_label = "DUPLICATE"
                elif top1 in distincts:
                    top1_label = "DISTINCT"
                elif top1 in ambiguous:
                    top1_label = "AMBIGUOUS"
                nomatch_row = {
                    "query_id": qid,
                    "family_id": query["family_id"],
                    "root_id": query["root_id"],
                    "category": query["category"],
                    "candidate": name,
                    "top1": top1,
                    "top1_class": top1_label,
                    "top1_is_dangerous": qm["top1_is_dangerous"],
                    "top3_dangerous_count": qm["top3_dangerous_count"],
                    "max_score": qm["max_score"],
                    "material_failure_pattern": _material_failure_pattern(
                        top1, duplicates, label_rows, family_kind
                    ),
                }
                nomatch_by_candidate[name].append(nomatch_row)
            nomatch_rows.append(
                {
                    "query_id": qid,
                    "family_id": query["family_id"],
                    "category": query["category"],
                    "bm25_top1": metrics_by_candidate["bm25"]["top1"],
                    "embedding_top1": metrics_by_candidate["embedding"]["top1"],
                    "rrf_top1": metrics_by_candidate["rrf"]["top1"],
                    "bm25_top1_dangerous": metrics_by_candidate["bm25"]["top1_is_dangerous"],
                    "embedding_top1_dangerous": metrics_by_candidate["embedding"]["top1_is_dangerous"],
                    "rrf_top1_dangerous": metrics_by_candidate["rrf"]["top1_is_dangerous"],
                    "max_qwen_cosine": metrics_by_candidate["embedding"]["max_score"],
                    "embedding_top3_dangerous_count": metrics_by_candidate["embedding"]["top3_dangerous_count"],
                }
            )
        gold = sorted(duplicates)
        top_qwen = metrics_by_candidate["embedding"]["top1"]
        top_meta = next((row for row in label_rows if row["record_id"] == top_qwen), {})
        if (
            query["category"] in {"numerical_near_duplicate_no_match", "same_decision_type_wrong_instance"}
            or top_meta.get("material_conflict") in MATERIAL_CONFLICTS
        ):
            numerical_rows.append(
                {
                    "query_id": qid,
                    "category": query["category"],
                    "family_kind": family_kind,
                    "gold_duplicate_ids": gold,
                    "embedding_top1": top_qwen,
                    "material_conflicting_attribute": top_meta.get("material_conflict"),
                    "wrong_material_instance_outranked_duplicate": (
                        family_kind == "MATCH"
                        and top_qwen not in duplicates
                        and bool(top_meta.get("material_conflict"))
                    ),
                    "bm25_top1": metrics_by_candidate["bm25"]["top1"],
                    "rrf_top1": metrics_by_candidate["rrf"]["top1"],
                }
            )

    overall = {name: aggregate_match_metrics(rows) for name, rows in per_candidate_match.items()}
    qwen_mrr = [float(row["mrr"]) for row in per_candidate_match["embedding"]]
    bm25_mrr = [float(row["mrr"]) for row in per_candidate_match["bm25"]]
    rrf_mrr = [float(row["mrr"]) for row in per_candidate_match["rrf"]]
    qwen_r1 = [float(row["recall_at_1"]) for row in per_candidate_match["embedding"]]
    bm25_r1 = [float(row["recall_at_1"]) for row in per_candidate_match["bm25"]]
    rrf_r1 = [float(row["recall_at_1"]) for row in per_candidate_match["rrf"]]
    qwen_pair = [float(row["pairwise_preference_accuracy"] or 0.0) for row in per_candidate_match["embedding"]]
    bm25_pair = [float(row["pairwise_preference_accuracy"] or 0.0) for row in per_candidate_match["bm25"]]
    rrf_pair = [float(row["pairwise_preference_accuracy"] or 0.0) for row in per_candidate_match["rrf"]]
    bootstrap = {
        "qwen_minus_bm25_mrr": paired_bootstrap_delta(qwen_mrr, bm25_mrr),
        "rrf_minus_bm25_mrr": paired_bootstrap_delta(rrf_mrr, bm25_mrr),
        "qwen_minus_bm25_recall_at_1": paired_bootstrap_delta(qwen_r1, bm25_r1),
        "rrf_minus_bm25_recall_at_1": paired_bootstrap_delta(rrf_r1, bm25_r1),
        "qwen_minus_bm25_pairwise_preference": paired_bootstrap_delta(qwen_pair, bm25_pair),
        "rrf_minus_bm25_pairwise_preference": paired_bootstrap_delta(rrf_pair, bm25_pair),
    }
    qwen_wins = sum(1 for row in match_rows if row["embedding_genuine_win_over_bm25"])
    bm25_wins = sum(
        1
        for row in match_rows
        if genuine_win(row["bm25_first_duplicate_rank"], row["embedding_first_duplicate_rank"])
    )
    ties = len(match_rows) - qwen_wins - bm25_wins
    gate = _apply_development_gate(overall, match_rows, nomatch_by_candidate)
    win_families = [
        {
            "query_id": row["query_id"],
            "category": row["category"],
            "embedding_win": row["embedding_genuine_win_over_bm25"],
            "rrf_win": row["rrf_genuine_win_over_bm25"],
            "outcome": row["outcome"],
        }
        for row in match_rows
        if row["embedding_genuine_win_over_bm25"] or row["rrf_genuine_win_over_bm25"]
    ]
    dangerous_rates = {
        name: dangerous_top1_rate(nomatch_by_candidate[name]) for name in ("bm25", "embedding", "rrf")
    }

    result = {
        "experiment_id": CACHE_NAMESPACE,
        "split": "development",
        "final_status": FINAL_STATUS,
        "final_scored": False,
        "final_rankings_inspected": False,
        "production_integration_authorised": False,
        "development_status": gate["verdict"],
        "development_opening_gate": gate,
        "match_overall": overall,
        "no_match_diagnostics": {
            "n_families": len(nomatch_rows),
            "families": nomatch_rows,
            "dangerous_top1_rate": dangerous_rates,
        },
        "deltas": {
            "qwen_minus_bm25_mrr": overall["embedding"]["mrr"] - overall["bm25"]["mrr"],
            "qwen_minus_bm25_recall_at_1": overall["embedding"]["recall_at_1"] - overall["bm25"]["recall_at_1"],
            "qwen_minus_bm25_pairwise_preference": (overall["embedding"]["pairwise_preference_accuracy"] or 0.0)
            - (overall["bm25"]["pairwise_preference_accuracy"] or 0.0),
            "rrf_minus_bm25_mrr": overall["rrf"]["mrr"] - overall["bm25"]["mrr"],
            "rrf_minus_bm25_recall_at_1": overall["rrf"]["recall_at_1"] - overall["bm25"]["recall_at_1"],
            "rrf_minus_bm25_pairwise_preference": (overall["rrf"]["pairwise_preference_accuracy"] or 0.0)
            - (overall["bm25"]["pairwise_preference_accuracy"] or 0.0),
        },
        "bootstrap": bootstrap,
        "family_win_counts": {
            "qwen_genuine_wins_over_bm25": qwen_wins,
            "bm25_genuine_wins_over_qwen": bm25_wins,
            "ties_or_non_genuine": ties,
        },
        "semantic_win_families": win_families,
        "match_families": match_rows,
        "numerical_version_instance_analysis": numerical_rows,
        "cache": {
            "namespace": CACHE_NAMESPACE,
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
            "n_development_records_encoded": len(event_texts),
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
    print("bm25", result["match_overall"]["bm25"])
    print("embedding", result["match_overall"]["embedding"])
    print("rrf", result["match_overall"]["rrf"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
