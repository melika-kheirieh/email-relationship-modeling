"""Semantic Deduplication v1 contracts. Ordinary tests must not load or download models."""

from __future__ import annotations

import ast
import json
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.embeddings.semantic_deduplication import CAND_EXP, DOCS, ER, EXPERIMENT, ROOT, SD, SL

from src.bm25 import BM25Index, tokenize
from src.bootstrap import paired_bootstrap_delta
from src.cache import VectorCache
from src.candidate_pool import construct_all_pools, construct_pool, record_is_eligible, pool_rule_payload
from src.data import (
    historical_forbidden_texts,
    label_index,
    load_candidate_pools,
    load_families,
    load_labels,
    load_queries,
    load_records,
    refuse_final_scoring,
    validate_benchmark,
)
from src.encode import resolve_vectors
from src.hashing import sha256_file, sha256_text
from src.metrics import (
    dangerous_top1_rate,
    family_outcome,
    genuine_win,
    ndcg_at_k,
    pairwise_preference_accuracy,
    recall_at_k,
)
from src.policy import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CACHE_NAMESPACE,
    DEDUP_INSTRUCTION,
    DEDUP_INSTRUCTION_SHA256,
    DEV_FAMILY_COUNT,
    DEV_MATCH_COUNT,
    DEV_NO_MATCH_COUNT,
    DEVELOPMENT_OPENING_GATE,
    DOCUMENT_PROMPT,
    EXPECTED_DATASET_HASHES,
    FINAL_EVALUATION_AUTHORISED,
    FINAL_FAMILY_COUNT,
    FINAL_MATCH_COUNT,
    FINAL_NO_MATCH_COUNT,
    FINAL_STATUS,
    FINAL_SUCCESS_GATE,
    FORBIDDEN_ACT_INSTRUCTION,
    FORBIDDEN_LINKING_INSTRUCTION,
    FORBIDDEN_RETRIEVAL_INSTRUCTION,
    HARD_MATCH_CATEGORIES,
    MATCH_CATEGORIES,
    MODEL_ID,
    MODEL_REVISION,
    NO_MATCH_CATEGORIES,
    POOL_MAX,
    POOL_MEDIAN_MAX,
    POOL_MEDIAN_MIN,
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
    records = load_records()
    development = load_queries("development")
    final = load_queries("final")
    families = load_families()["families"]
    pools = load_candidate_pools()
    assert len(development) == DEV_FAMILY_COUNT
    assert len(final) == FINAL_FAMILY_COUNT
    assert len(families) == TOTAL_FAMILY_COUNT == 36
    sizes = [row["pool_size"] for row in pools]
    assert min(sizes) >= POOL_MIN
    assert max(sizes) <= POOL_MAX
    assert POOL_MEDIAN_MIN <= statistics.median(sizes) <= POOL_MEDIAN_MAX
    assert all(8 <= size <= 16 for size in sizes)


def test_duplicate_distinct_ambiguous_contract():
    rel = label_index(load_labels())
    for query in load_queries("development") + load_queries("final"):
        labels = rel[query["query_id"]]
        for record_id in labels["DUPLICATE"]:
            assert record_id not in labels["DISTINCT"]
            assert record_id not in labels["AMBIGUOUS"]
        for record_id in labels["DISTINCT"]:
            assert record_id not in labels["DUPLICATE"]
        for row in load_labels():
            if row["query_id"] != query["query_id"]:
                continue
            assert row["label"] in {"DUPLICATE", "DISTINCT", "AMBIGUOUS"}


def test_match_no_match_family_classification():
    development = load_queries("development")
    final = load_queries("final")
    rel = label_index(load_labels())
    assert sum(1 for row in development if row["family_kind"] == "MATCH") == DEV_MATCH_COUNT
    assert sum(1 for row in development if row["family_kind"] == "NO_MATCH") == DEV_NO_MATCH_COUNT
    assert sum(1 for row in final if row["family_kind"] == "MATCH") == FINAL_MATCH_COUNT
    assert sum(1 for row in final if row["family_kind"] == "NO_MATCH") == FINAL_NO_MATCH_COUNT
    for query in development + final:
        labels = rel[query["query_id"]]
        if query["family_kind"] == "MATCH":
            assert labels["DUPLICATE"]
            assert query["category"] in MATCH_CATEGORIES
        else:
            assert not labels["DUPLICATE"]
            assert query["category"] in NO_MATCH_CATEGORIES


def test_candidate_pool_schema_and_reconstruction():
    records = load_records()
    queries = load_queries("development") + load_queries("final")
    frozen = {row["query_id"]: row["record_ids"] for row in load_candidate_pools()}
    rebuilt = {row["query_id"]: row["record_ids"] for row in construct_all_pools(queries, records)}
    assert frozen == rebuilt
    rule = pool_rule_payload()
    assert rule["uses_embeddings"] is False
    assert rule["uses_bm25"] is False
    assert rule["uses_gold_labels"] is False
    assert rule["uses_duplicate_label"] is False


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
    names = set(record_is_eligible.__code__.co_names) | set(construct_pool.__code__.co_names)
    assert "cosine" not in names
    assert "Qwen" not in names
    assert "BM25Index" not in names


def test_every_match_pool_contains_duplicate_and_hard_negatives():
    rel = label_index(load_labels())
    pools = {row["query_id"]: set(row["record_ids"]) for row in load_candidate_pools()}
    queries = {row["query_id"]: row for row in load_queries("development") + load_queries("final")}
    for qid, pool in pools.items():
        assert rel[qid]["HARD_NEGATIVE"]
        assert rel[qid]["HARD_NEGATIVE"] <= pool
        if queries[qid]["family_kind"] == "MATCH":
            assert rel[qid]["DUPLICATE"] <= pool
        else:
            assert not rel[qid]["DUPLICATE"]


def test_dangerous_near_duplicate_schema():
    for row in load_labels():
        assert "dangerous_near_duplicate" in row
        if row["dangerous_near_duplicate"]:
            assert row["label"] == "DISTINCT"
        if row["label"] == "DUPLICATE":
            assert row["dangerous_near_duplicate"] is False


def test_family_independence_and_no_root_leakage():
    families = load_families()["families"]
    roots = [row["root_id"] for row in families]
    assert len(roots) == len(set(roots))
    dev = {row["root_id"] for row in families if row["split"] == "development"}
    final = {row["root_id"] for row in families if row["split"] == "final"}
    assert not (dev & final)
    assert set(REQUIRED_CATEGORIES) <= {row["category"] for row in families}
    dev_cats = [row["category"] for row in families if row["split"] == "development"]
    final_cats = [row["category"] for row in families if row["split"] == "final"]
    assert sorted(dev_cats) == sorted(REQUIRED_CATEGORIES)
    for category in REQUIRED_CATEGORIES:
        assert final_cats.count(category) == 2


def test_final_is_sealed_unopened():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["final_status"] == FINAL_STATUS == "SEALED_UNOPENED"
    assert freeze["final_scored"] is False
    assert FINAL_EVALUATION_AUTHORISED is False
    with pytest.raises(ValueError, match="SEALED_UNOPENED"):
        refuse_final_scoring("final")
    assert not (EXPERIMENT / "runs" / "final").exists()


def test_no_prior_experiment_scenario_reuse():
    forbidden = historical_forbidden_texts()
    for query in load_queries("development") + load_queries("final"):
        assert query["text"].strip() not in forbidden
    for record in load_records():
        assert record["text"].strip() not in forbidden


def test_exact_qwen_pin_and_instruction_hash():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["model"]["model_id"] == MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert freeze["model"]["model_revision"] == MODEL_REVISION == TOKENIZER_REVISION
    assert freeze["model"]["model_revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert freeze["instruction"] == DEDUP_INSTRUCTION
    assert sha256_text(DEDUP_INSTRUCTION) == DEDUP_INSTRUCTION_SHA256 == freeze["instruction_sha256"]
    assert DEDUP_INSTRUCTION != FORBIDDEN_ACT_INSTRUCTION
    assert DEDUP_INSTRUCTION != FORBIDDEN_RETRIEVAL_INSTRUCTION
    assert DEDUP_INSTRUCTION != FORBIDDEN_LINKING_INSTRUCTION
    formatted = format_query_input("hello")
    assert formatted.startswith("Instruct:")
    assert "Query:hello" in formatted
    assert format_document_input("hello") == "hello"
    assert not format_document_input("hello").startswith("Instruct:")
    assert freeze["cache_namespace"] == CACHE_NAMESPACE == "semantic_deduplication_v1"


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


def test_metric_correctness_pairwise_and_genuine_win_rule():
    assert recall_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert recall_at_k(["b", "a"], {"b"}, 1) == 1.0
    assert ndcg_at_k(["rel1", "rel2"], {"rel1", "rel2"}, 3) == pytest.approx(1.0)
    assert genuine_win(1, 8) is True
    assert genuine_win(2, 6) is True
    assert genuine_win(2, 3) is False
    assert genuine_win(1, 2) is False
    assert family_outcome(1, 1, 1) == "TIE"
    pref = pairwise_preference_accuracy({"d": 0.9, "n": 0.1}, {"d"}, {"n"})
    assert pref == 1.0
    tie = pairwise_preference_accuracy({"d": 0.5, "n": 0.5}, {"d"}, {"n"})
    assert tie == 0.5
    assert dangerous_top1_rate([{"top1_is_dangerous": True}, {"top1_is_dangerous": False}]) == 0.5


def test_paired_bootstrap_determinism():
    a = [1.0, 0.5, 0.0, 1.0]
    b = [0.5, 0.5, 0.5, 0.0]
    left = paired_bootstrap_delta(a, b)
    right = paired_bootstrap_delta(a, b)
    assert left == right
    assert left["resamples"] == float(BOOTSTRAP_RESAMPLES)
    assert left["seed"] == float(BOOTSTRAP_SEED)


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


def test_production_isolation():
    assert (ROOT / "requirements.txt").read_text(encoding="utf-8").strip() == "pytest==9.1.1"
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "Qwen" not in dockerfile
    for path in (ROOT / "submission" / "src").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "semantic_deduplication" not in source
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
        "records": EXPERIMENT / "data" / "records.jsonl",
        "development": EXPERIMENT / "data" / "development.jsonl",
        "final": EXPERIMENT / "data" / "final.jsonl",
        "labels": EXPERIMENT / "data" / "labels.jsonl",
        "candidate_pools": EXPERIMENT / "data" / "candidate_pools.json",
        "families": EXPERIMENT / "data" / "families.json",
    }
    for key, path in mapping.items():
        assert freeze["hashes"][key] == sha256_file(path) == EXPECTED_DATASET_HASHES[key]
    assert freeze["source_main_sha"] == SOURCE_MAIN_SHA == "63ca04a5a11a394827f86055ab14204bf88d5f1e"
    assert freeze["development_opening_gate"]["recall_at_1_min"] == 0.67
    assert freeze["final_success_gate"]["mrr_min"] == 0.84
    assert freeze["bm25"]["k1"] == 1.5
    assert freeze["rrf"]["k"] == 60
    assert freeze["bootstrap"]["resamples"] == 10000
    assert freeze["bootstrap"]["seed"] == 20260901
    assert DOCUMENT_PROMPT == "NONE"
    assert DEVELOPMENT_OPENING_GATE["role"] == "permission_to_open_final_only_not_keep"
    assert FINAL_SUCCESS_GATE["does_not_authorise_automatic_merge"] is True
    assert HARD_MATCH_CATEGORIES


def test_pool_eligibility_ignores_labels():
    query = load_queries("development")[0]
    records = load_records()
    eligible = [row for row in records if record_is_eligible(row, query)]
    assert {row["record_id"] for row in eligible} == set(
        next(p["record_ids"] for p in load_candidate_pools() if p["query_id"] == query["query_id"])
    )


def test_no_previous_experiment_modifications():
    assert (ER / "FINAL.json").is_file()
    assert (SL / "FINAL.json").is_file()
    assert json.loads((ER / "FINAL.json").read_text(encoding="utf-8"))["status"] == (
        "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    )
    assert json.loads((SL / "FINAL.json").read_text(encoding="utf-8"))["status"] == (
        "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    )
    assert (SD / "FINAL.json").is_file()
    assert json.loads((SD / "FINAL.json").read_text(encoding="utf-8"))["overall_status"] == "CLOSED_NO_INTEGRATION"


def test_development_results_keep_final_sealed():
    results = _json(EXPERIMENT / "development_results.json")
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert results["final_status"] == freeze["final_status"] == "SEALED_UNOPENED"
    assert results["final_scored"] is False
    assert results["final_rankings_inspected"] is False
    assert results["production_integration_authorised"] is False
    assert results["split"] == "development"
    assert results["development_status"] in {
        "DEVELOPMENT_COMPLETE_READY_FOR_FINAL",
        "DEVELOPMENT_REJECTED_DO_NOT_OPEN_FINAL",
    }
    assert results["cache"]["lookup_before_model_load"] is True
    assert results["cache"]["replay_model_loaded"] is False
    assert results["cache"]["replay_document_misses"] == 0
    assert results["cache"]["replay_query_misses"] == 0
    assert results["cache"]["fresh_model_download"] is False
    assert not (EXPERIMENT / "runs" / "final").exists()
    docs = (DOCS / "DEVELOPMENT.md").read_text(encoding="utf-8")
    assert results["development_status"] in docs
    assert "SEALED_UNOPENED" in docs
    assert (EXPERIMENT / "README.md").is_file()
    assert (DOCS / "EXPERIMENT.md").is_file()
    assert (DOCS / "DATASET.md").is_file()
    assert (DOCS / "DEVELOPMENT.md").is_file()
    closeout = _json(EXPERIMENT / "FINAL.json")
    assert closeout["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert closeout["development_gate"] == "FAILED"
    assert closeout["final_status"] == "SEALED_UNOPENED"
    assert closeout["final_scored"] is False
    assert closeout["final_rankings_inspected"] is False
    assert closeout["genuine_semantic_wins"] == 1
    assert "embeddings do not work" in closeout["does_not_claim"]
    closeout_md = (DOCS / "FINAL.md").read_text(encoding="utf-8")
    assert "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED" in closeout_md
    assert "SEALED_UNOPENED" in closeout_md
    assert "Do not open final" in (DOCS / "DEVELOPMENT.md").read_text(encoding="utf-8")
    text = (EXPERIMENT / "README.md").read_text(encoding="utf-8")
    assert "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED" in text
    assert "KEEP_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION**" not in text
