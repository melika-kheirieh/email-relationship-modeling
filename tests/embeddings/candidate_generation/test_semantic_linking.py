"""Semantic Linking v1 contracts. Ordinary tests must not load or download models."""

from __future__ import annotations

import ast
import json
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.embeddings.semantic_linking import CAND_EXP, ER, EXPERIMENT, ROOT, SD

from src.bm25 import BM25Index, tokenize
from src.bootstrap import paired_bootstrap_delta
from src.cache import VectorCache
from src.candidate_pool import construct_all_pools, construct_pool, event_is_eligible, pool_rule_payload
from src.data import (
    historical_forbidden_texts,
    load_candidate_pools,
    load_events,
    load_families,
    load_queries,
    load_relevance,
    refuse_final_scoring,
    relevance_index,
    validate_benchmark,
)
from src.encode import resolve_vectors
from src.hashing import sha256_file, sha256_text
from src.metrics import family_outcome, genuine_win, ndcg_at_k, recall_at_k
from src.policy import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    DEV_FAMILY_COUNT,
    DEVELOPMENT_OPENING_GATE,
    DOCUMENT_PROMPT,
    EXPECTED_DATASET_HASHES,
    FINAL_EVALUATION_AUTHORISED,
    FINAL_FAMILY_COUNT,
    FINAL_STATUS,
    FINAL_SUCCESS_GATE,
    FORBIDDEN_ACT_INSTRUCTION,
    FORBIDDEN_RETRIEVAL_INSTRUCTION,
    HARD_CATEGORIES,
    LINKING_INSTRUCTION,
    LINKING_INSTRUCTION_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    NUMERICAL_CATEGORIES,
    POOL_MAX,
    POOL_MIN,
    REQUIRED_CATEGORIES,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    SOURCE_MAIN_SHA,
    TOKENIZER_REVISION,
    TOTAL_FAMILY_COUNT,
)
from src.ranking import cosine, rank_by_cosine
from src.representation import format_document_input, format_query_input
from src.rrf import fuse_rankings


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_schema_and_sizes():
    validate_benchmark()
    events = load_events()
    development = load_queries("development")
    final = load_queries("final")
    families = load_families()["families"]
    pools = load_candidate_pools()
    assert len(development) == DEV_FAMILY_COUNT
    assert len(final) == FINAL_FAMILY_COUNT
    assert len(families) == TOTAL_FAMILY_COUNT == 36
    assert len(events) >= 90
    sizes = [row["pool_size"] for row in pools]
    assert min(sizes) >= POOL_MIN
    assert max(sizes) <= POOL_MAX
    assert POOL_MIN <= statistics.median(sizes) <= 14


def test_relevance_contract():
    rel = relevance_index(load_relevance())
    for query in load_queries("development") + load_queries("final"):
        labels = rel[query["query_id"]]
        assert labels["RELEVANT"]
        for event_id in labels["RELEVANT"]:
            assert event_id not in labels["IRRELEVANT"]
            assert event_id not in labels["AMBIGUOUS"]


def test_candidate_pool_schema_and_reconstruction():
    events = load_events()
    queries = load_queries("development") + load_queries("final")
    frozen = {row["query_id"]: row["event_ids"] for row in load_candidate_pools()}
    rebuilt = {row["query_id"]: row["event_ids"] for row in construct_all_pools(queries, events)}
    assert frozen == rebuilt
    rule = pool_rule_payload()
    assert rule["uses_embeddings"] is False
    assert rule["uses_bm25"] is False
    assert rule["uses_gold_labels"] is False


def test_no_embedding_use_in_pool_construction():
    src = (EXPERIMENT / "src" / "candidate_pool.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[-1])
    assert "bm25" not in imported
    assert "encode" not in imported
    assert "backend" not in imported
    assert "ranking" not in imported
    names = set(event_is_eligible.__code__.co_names) | set(construct_pool.__code__.co_names)
    assert "cosine" not in names
    assert "Qwen" not in names
    assert "BM25Index" not in names


def test_every_pool_contains_gold_and_hard_negatives():
    rel = relevance_index(load_relevance())
    pools = {row["query_id"]: set(row["event_ids"]) for row in load_candidate_pools()}
    for qid, pool in pools.items():
        assert rel[qid]["RELEVANT"] <= pool
        assert rel[qid]["HARD_NEGATIVE"]
        assert rel[qid]["HARD_NEGATIVE"] <= pool


def test_family_independence_and_no_root_leakage():
    families = load_families()["families"]
    roots = [row["root_id"] for row in families]
    assert len(roots) == len(set(roots))
    dev = {row["root_id"] for row in families if row["split"] == "development"}
    final = {row["root_id"] for row in families if row["split"] == "final"}
    assert not (dev & final)
    assert set(REQUIRED_CATEGORIES) <= {row["category"] for row in families}


def test_final_is_sealed_unopened():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["final_status"] == FINAL_STATUS == "SEALED_UNOPENED"
    assert freeze["final_scored"] is False
    assert FINAL_EVALUATION_AUTHORISED is False
    with pytest.raises(ValueError, match="SEALED_UNOPENED"):
        refuse_final_scoring("final")


def test_no_evidence_retrieval_or_semantic_decision_reuse():
    forbidden = historical_forbidden_texts()
    for query in load_queries("development") + load_queries("final"):
        assert query["text"].strip() not in forbidden
    for event in load_events():
        assert event["text"].strip() not in forbidden


def test_exact_qwen_pin_and_instruction_hash():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["model"]["model_id"] == MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert freeze["model"]["model_revision"] == MODEL_REVISION == TOKENIZER_REVISION
    assert freeze["model"]["model_revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert freeze["instruction"] == LINKING_INSTRUCTION
    assert sha256_text(LINKING_INSTRUCTION) == LINKING_INSTRUCTION_SHA256 == freeze["instruction_sha256"]
    assert LINKING_INSTRUCTION != FORBIDDEN_ACT_INSTRUCTION
    assert LINKING_INSTRUCTION != FORBIDDEN_RETRIEVAL_INSTRUCTION
    formatted = format_query_input("hello")
    assert formatted.startswith("Instruct:")
    assert "Query:hello" in formatted
    assert format_document_input("hello") == "hello"
    assert not format_document_input("hello").startswith("Instruct:")


def test_deterministic_bm25():
    docs = [("a", "alpha beta"), ("b", "alpha gamma")]
    left = BM25Index(docs).score("alpha")
    right = BM25Index(docs).score("alpha")
    assert left == right
    assert tokenize("Alpha-Beta 2") == ["alpha", "beta", "2"]


def test_cosine_ranking_descending():
    ranked = rank_by_cosine([1.0, 0.0], [("x", [1.0, 0.0]), ("y", [0.0, 1.0])])
    assert [doc_id for doc_id, _ in ranked] == ["x", "y"]
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_deterministic_rrf():
    fused = fuse_rankings({"bm25": [("d1", 1.0), ("d2", 0.5)], "embedding": [("d2", 1.0), ("d1", 0.5)]})
    assert fused[0][0] in {"d1", "d2"}
    again = fuse_rankings({"bm25": [("d1", 1.0), ("d2", 0.5)], "embedding": [("d2", 1.0), ("d1", 0.5)]})
    assert fused == again


def test_metric_correctness_and_genuine_win_rule():
    assert recall_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert recall_at_k(["b", "a"], {"b"}, 1) == 1.0
    assert ndcg_at_k(["rel1", "rel2"], {"rel1", "rel2"}, 3) == pytest.approx(1.0)
    assert genuine_win(1, 8) is True
    assert genuine_win(2, 3) is False
    assert family_outcome(1, 1, 1) == "TIE"


def test_paired_bootstrap_determinism():
    a = [1.0, 0.5, 0.0, 1.0]
    b = [0.5, 0.5, 0.5, 0.0]
    left = paired_bootstrap_delta(a, b)
    right = paired_bootstrap_delta(a, b)
    assert left == right
    assert left["resamples"] == float(BOOTSTRAP_RESAMPLES)
    assert left["seed"] == float(BOOTSTRAP_SEED)


def test_numerical_hard_negative_detection():
    families = load_families()["families"]
    numerical = [row for row in families if row["category"] in NUMERICAL_CATEGORIES]
    assert numerical
    rel = load_relevance()
    flags = [row for row in rel if row.get("numerical_hard_negative")]
    assert flags


def test_cache_key_completeness_and_role_isolation(tmp_path):
    cache = VectorCache(tmp_path)
    text = "same text"
    cache.store_vector(text, [1.0, 0.0], role=ROLE_QUERY)

    def boom():
        raise AssertionError("document miss must not reuse query vectors or load a model")

    hits, missing, _legacy = cache.lookup_texts([text], role=ROLE_DOCUMENT)
    assert missing == [text]
    with pytest.raises(AssertionError, match="document miss"):
        resolve_vectors([text], role=ROLE_DOCUMENT, cache=cache, model_loader=boom)


def test_full_cache_hit_does_not_call_model_load(tmp_path):
    cache = VectorCache(tmp_path)
    text = "cached query"
    cache.store_vector(text, [0.0, 1.0], role=ROLE_QUERY)

    def boom():
        raise AssertionError("model loader must not be called on 100% cache hit")

    result = resolve_vectors([text], role=ROLE_QUERY, cache=cache, model_loader=boom)
    assert result.model_loaded is False
    assert result.cache_hits == 1
    assert result.cache_misses == 0
    assert result.lookup_before_model_load is True


def test_development_results_keep_final_sealed():
    results = _json(EXPERIMENT / "development_results.json")
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert results["final_status"] == freeze["final_status"] == "SEALED_UNOPENED"
    assert results["final_scored"] is False
    assert results["final_rankings_inspected"] is False
    assert results["production_integration_authorised"] is False
    assert results["split"] == "development"
    assert results["development_status"] == "DEVELOPMENT_REJECTED_DO_NOT_OPEN_FINAL"
    assert results["development_opening_gate"]["open_final_authorised"] is False
    assert results["cache"]["lookup_before_model_load"] is True
    assert results["cache"]["replay_model_loaded"] is False
    assert results["cache"]["replay_document_misses"] == 0
    assert results["cache"]["replay_query_misses"] == 0
    assert results["cache"]["fresh_model_download"] is False
    assert not (EXPERIMENT / "runs" / "final").exists()
    docs = (
        ROOT
        / "docs"
        / "embeddings"
        / "candidate_generation"
        / "semantic_linking"
        / "DEVELOPMENT.md"
    )
    text = docs.read_text(encoding="utf-8")
    assert "DEVELOPMENT_REJECTED_DO_NOT_OPEN_FINAL" in text
    assert "SEALED_UNOPENED" in text
    assert "Do not open final" in text
    closeout = (
        ROOT
        / "docs"
        / "embeddings"
        / "candidate_generation"
        / "semantic_linking"
        / "FINAL.md"
    )
    closeout_text = closeout.read_text(encoding="utf-8")
    assert "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED" in closeout_text
    assert "SEALED_UNOPENED" in closeout_text
    from tests.helpers.embeddings.semantic_linking import DOCS

    assert (EXPERIMENT / "README.md").is_file()
    assert (DOCS / "EXPERIMENT.md").is_file()
    assert (DOCS / "DATASET.md").is_file()
    assert (DOCS / "FINAL.md").is_file()
    text = (EXPERIMENT / "README.md").read_text(encoding="utf-8")
    assert "KEEP_FOR_CONSTRAINED_SEMANTIC_LINKING**" not in text
    assert "SEALED_UNOPENED" in text


def test_production_isolation():
    assert (ROOT / "requirements.txt").read_text(encoding="utf-8").strip() == "pytest==9.1.1"
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "Qwen" not in dockerfile
    for path in (ROOT / "submission" / "src").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "semantic_linking" not in source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("experiments.embeddings")
    for path in (EXPERIMENT / "src").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("submission")


def test_ordinary_sources_do_not_import_torch_at_module_level():
    for name in ("bm25.py", "metrics.py", "candidate_pool.py", "bootstrap.py", "data.py"):
        tree = ast.parse((EXPERIMENT / "src" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in {"torch", "transformers"}
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch")
                assert not node.module.startswith("transformers")


def test_evaluate_refuses_final_split():
    denied = subprocess.run(
        [sys.executable, str(EXPERIMENT / "run_development.py"), "--split", "final"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied.returncode != 0
    assert "SEALED_UNOPENED" in (denied.stderr + denied.stdout)


def test_freeze_hashes_match_files():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    mapping = {
        "events": EXPERIMENT / "data" / "events.jsonl",
        "development": EXPERIMENT / "data" / "development.jsonl",
        "final": EXPERIMENT / "data" / "final.jsonl",
        "relevance": EXPERIMENT / "data" / "relevance.jsonl",
        "candidate_pools": EXPERIMENT / "data" / "candidate_pools.json",
        "families": EXPERIMENT / "data" / "families.json",
    }
    for key, path in mapping.items():
        assert freeze["hashes"][key] == sha256_file(path) == EXPECTED_DATASET_HASHES[key]
    assert freeze["source_main_sha"] == SOURCE_MAIN_SHA
    assert freeze["development_opening_gate"]["recall_at_1_min"] == 0.60
    assert freeze["final_success_gate"]["mrr_min"] == 0.80
    assert freeze["bm25"]["k1"] == 1.5
    assert freeze["rrf"]["k"] == 60
    assert freeze["bootstrap"]["resamples"] == 10000


def test_closeout_keeps_final_sealed():
    closeout = _json(EXPERIMENT / "FINAL.json")
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    results = _json(EXPERIMENT / "development_results.json")
    assert closeout["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert closeout["development_gate"] == "FAILED"
    assert closeout["final_status"] == freeze["final_status"] == results["final_status"] == "SEALED_UNOPENED"
    assert closeout["final_scored"] is False
    assert closeout["final_rankings_inspected"] is False
    assert closeout["production_integration_authorised"] is False
    assert closeout["genuine_semantic_wins"] == 2
    assert closeout["dataset_hashes"]["events"] == freeze["hashes"]["events"] == EXPECTED_DATASET_HASHES["events"]
    assert closeout["dataset_hashes"]["final"] == freeze["hashes"]["final"] == EXPECTED_DATASET_HASHES["final"]
    assert not (EXPERIMENT / "runs" / "final").exists()
    assert not (EXPERIMENT / "runs" / "development" / "final_rankings.json").exists()
    assert "embeddings do not work" in closeout["does_not_claim"]
    assert "production linking is justified" in closeout["does_not_claim"]
    umbrella = _json(ROOT / "experiments" / "embeddings" / "FINAL.json")
    assert umbrella["candidate_generation"]["semantic_linking"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert umbrella["candidate_generation"]["evidence_retrieval"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert umbrella["candidate_generation"]["semantic_deduplication"] != "KEEP_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION"
    assert (SD / "FINAL.json").is_file()
    er_final = _json(ER / "FINAL.json")
    assert er_final["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert (CAND_EXP / "semantic_deduplication").is_dir()
    src = (EXPERIMENT / "src" / "evaluate.py").read_text(encoding="utf-8")
    assert "final_diagnostic" not in src


def test_pool_eligibility_ignores_labels():
    query = load_queries("development")[0]
    events = load_events()
    eligible = [row for row in events if event_is_eligible(row, query)]
    assert {row["event_id"] for row in eligible} == set(
        next(p["event_ids"] for p in load_candidate_pools() if p["query_id"] == query["query_id"])
    )
    assert HARD_CATEGORIES
    assert DOCUMENT_PROMPT == "NONE"
    assert DEVELOPMENT_OPENING_GATE["role"] == "permission_to_open_final_only_not_keep"
    assert FINAL_SUCCESS_GATE["does_not_authorise_production_trusted_linking"] is True
